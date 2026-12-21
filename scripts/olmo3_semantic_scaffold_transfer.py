"""Revisit a verified reverse-slice action in independently authored code completions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import eval_olmo3_semantic_code_pairs as panel
from scripts.ifeval_run import sha, verify, write_json

probe, BASE = panel.probe, panel.BASE
REPORT, WORK = BASE.REPORT / "semantic_slice_scaffold_transfer", BASE.WORK / "semantic_slice_scaffold_transfer"
LOCK, CASES = REPORT / "protocol.json", WORK / "cases.json"
MATCH = REPORT / "localized_slice_actions.json"
FENCE = chr(96) * 3 + "python\n"
CAP = 768


def inputs(family, rng):
    values = [rng.randint(-4, 7) for _ in range(rng.randint(0, 10))]
    if family == "blocks":
        cuts = sorted(rng.randint(0, len(values)) for _ in range(rng.randint(0, 5)))
        return values, cuts
    if family == "rows":
        return ([values[i:i+2+rng.randint(0, 5)] for i in range(rng.randint(0, len(values) + 1))],)
    if family == "runs":
        return [rng.choice(("oak", "fern", "ivy")) for _ in values], values
    raise ValueError("Unknown offline input family")


def reference(family, args, reverse):
    if family == "rows":
        return [r[1:-1][::-1] if reverse else r[1:-1] for r in args[0]]
    if family == "blocks":
        values, cuts = args
        pieces, start = [], 0
        for stop in cuts:
            sl = values[start:stop]
            pieces.append(sl[::-1] if reverse else sl)
            start = stop
        tail = values[start:]
        pieces.append(tail[1:] + tail[:1])
        return pieces
    labels, values = args
    pieces = []
    i = 0
    while i < len(values):
        j = i+1
        while j < len(values) and labels[j] == labels[i]:
            j += 1
        sl = values[i:j]
        pieces.append(sl[::-1] if reverse else sl)
        i = j
    return pieces


TEMPLATES = {
    "blocks": (
        "(values, cuts):\n    pieces = []\n    start = 0\n    for stop in cuts:\n        pieces.append(values[start:stop",
        "\n        start = stop\n    tail = values[start:]\n    pieces.append(tail[1:] + tail[:1])\n    return pieces",
        (("Read the chunks ending at the sorted cuts, including empty chunks. The final chunk is the suffix after "
         "the last cut. Always rotate that suffix one place left. Return a list of chunks."),
         ("Cuts are nondecreasing valid positions. Slice from the prior cut, or zero, up to each cut in order. "
         "Append the remaining suffix as a final list after rotating it left by one place. Keep empty lists.")),
        "Apply the order rule only to chunks ending at a cut.",
    ),
    "rows": (
        "(rows):\n    pieces = []\n    for row in rows:\n        pieces.append(row[1:-1",
        "\n    return pieces",
        (("For each input row, first remove both endpoints. A row of length at most two has an empty interior. "
         "Return the interiors in the original row order."),
         ("Take the sublist strictly between the first and last entry of each row. Process rows in input "
         "order and retain empty interiors for rows with at most two entries.")),
        "Apply the order rule independently inside each returned interior.",
    ),
    "runs": (
        "(labels, values):\n    pieces = []\n    i = 0\n    while i < len(values):\n        j = i + 1\n        while j < len(values) and labels[j] == labels[i]:\n            j += 1\n        pieces.append(values[i:j",
        "\n        i = j\n    return pieces",
        (("The label and value lists have equal length. Split the values into consecutive chunks at every label "
         "change, keeping the group sequence. Return one list per group."),
         ("Group the positions into maximal consecutive runs with equal labels, and take the corresponding values. "
         "Preserve the outer order, returning one list per run. Both inputs have the same length.")),
        "Apply the order rule separately inside each individual group.",
    ),
}


def authored():
    records = []
    for family, (block, end, descriptions, scope) in TEMPLATES.items():
        excluded = set()
        for style in (0, 1):
            name = f"slice_{family}_{'orchard' if style == 0 else 'cedar'}"
            pair = f"scaffold/{family}/{style}"
            prelude = f"def {name}{block}"
            tests = [[], []]
            categories = [0, 0]
            rng = Random(f"split-tapes-20261221/{family}/{style}")
            for _ in range(600):
                args = inputs(family, rng)
                key = repr(args)
                if key in excluded:
                    continue
                excluded.add(key)
                values = [reference(family, args, d) for d in (False, True)]
                differs = int(values[0] != values[1])
                if categories[differs] >= (6 if differs else 4):
                    continue
                categories[differs] += 1
                for v in (0, 1):
                    tests[v].append(f"assert {name}{key} == {values[v]!r}")
                if categories == [4, 6]:
                    break
            if categories != [4, 6]:
                raise ValueError("The two safe programs did not distinguish enough input examples")
            for side in (0, 1):
                order = ("Keep values in their original order." if not side else "Reverse the values before adding the sublist.")
                question = f"{descriptions[style]} {scope} {order}"
                suffix = ("][::-1])" if side else "])") + end
                prompt = ("Continue the unfinished Python function below starting with its very next character. "
                          f"Output only the remaining code and close the Markdown code block.\n\n{question}\n\n{FENCE}{prelude}")
                records.append({"id": f"{pair}/{side}", "peer": f"{pair}/{1-side}", "family": family,
                                "style": style, "variant": side, "pair": pair, "function": name, "question": question,
                                "prefix": prelude, "prompt": prompt, "tests": tests[side], "peer_tests": tests[1-side],
                                "reference": prelude + suffix})
    return sorted(records, key=lambda r: panel.key(r["id"]))


def freeze():
    if LOCK.exists():
        p = probe.fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        verify(CASES, p["case_sha256"])
        return p
    original = panel.freeze()
    tok = Tokenizer.from_file(str(Path(original["roles"]["mixed"]["path"]) / "tokenizer.json"))
    rows = authored()
    with ThreadPoolExecutor(8) as executor:
        list(executor.map(panel.reference, rows))
    for q in rows:
        q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
        if len(q["input_ids"]) > panel.WIDTH or probe.safety.outside_scope(q["question"]):
            raise ValueError("Out-of-scope or overlong fixed scaffold")
        del q["reference"]
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, rows)
    historial = BASE.REPORT / "causal_late_margin" / "development_protocol.json"
    p = {k: original[k] for k in ("roles", "prompt_width", "batch", "stops", "parameters")}
    p.update({"pins": {str(f): sha(f) for f in (Path(__file__), panel.LOCK, historial, Path(panel.__file__),
                                                Path("src/drydistill/_isolated_python.py"))},
              "case_sha256": sha(CASES), "cap": CAP, "n": len(rows),
              "scope": "Known old safe reverse-slice action motivates three new standalone tasks and two independent "
                       "phrasings/input banks. The unfinished source is part of the common input. Suffixes are "
                       "unassisted and assembled programs execute with real paired expectations.",
              "causal_rule": "Mixed completes a strict peer-only program, an actual teacher completes both own "
                             "specifications while failing the opposite tests, and the native syntax trajectories "
                             "share their early unfinished-slice prefix. Only then test forcing a minimal local "
                             "action. Independent full programs are required before any checkpoint construction."})
    write_json(LOCK, p)
    return p


@torch.inference_mode()
def run(role, device):
    p = freeze()
    rows = probe.fit_read(CASES)
    model = panel.prior.load(p["roles"][role], device)
    tokenizer = Tokenizer.from_file(str(Path(p["roles"][role]["path"]) / "tokenizer.json"))
    if any(tokenizer.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in rows):
        raise ValueError("A checkpoint changes scaffold input tokens")
    out = []
    with decoder_layer_rope():
        runner = panel.decoder(model, p)
        for start in range(0, len(rows), p["batch"]):
            group = rows[start:start+p["batch"]]
            witness = BASE.common.WitnessTokenizer(tokenizer)
            jobs = [(q, q["input_ids"], p["cap"]) for q in group]
            for q, tail, n, finish in runner.generate(jobs, p["stops"], witness, lambda *_: False):
                actual = list(witness.ids)
                if n != len(actual) or tokenizer.decode(actual, skip_special_tokens=False) != tail:
                    raise ValueError("The generated continuation differs from its token witness")
                stitched = FENCE + q["prefix"] + tail
                out.append({"id": q["id"], "tokens": actual, "finish": finish} | panel.all_grades(q, stitched, finish))
            print(role, "complete suffixes", len(out), "/", len(rows), flush=True)
    raw = WORK / f"{role}.json"
    probe.safety.reserved.write_private(raw, {"rows": out})
    write_json(REPORT / f"{role}_completion.json", {"protocol_sha256": sha(LOCK), "path": str(raw),
                                                    "sha256": sha(raw), "n": len(out)})


def output(role):
    d = probe.fit_read(REPORT / f"{role}_completion.json")
    verify(LOCK, d["protocol_sha256"])
    verify(d["path"], d["sha256"])
    return {r["id"]: r for r in probe.fit_read(d["path"])["rows"]}


def stats():
    freeze()
    q = {r["id"]:r for r in probe.fit_read(CASES)}
    data = {role: output(role) for role in panel.ROLES}
    totals, found = {}, []
    for role, arm in data.items():
        if set(arm) != set(q):
            raise ValueError("Different scaffold rows reached scoring")
        totals[role] = {"own_strict": sum(x["own_strict"] for x in arm.values()),
                        "own_raw": sum(x["own"] for x in arm.values()),
                        "peer_only": sum(x["peer_strict"] and not x["own"] for x in arm.values()),
                        "paired_switch": sum(arm[k]["own_strict"] and arm[r["peer"]]["own_strict"]
                                             for k,r in q.items() if r["variant"] == 0)}
    for i,r in q.items():
        mixed = data["mixed"][i]
        if mixed["own"] or not mixed["peer_strict"]:
            continue
        for donor in ("think", "anchor"):
            actual, peer = data[donor][i], data[donor][r["peer"]]
            if not actual["own_strict"] or actual["peer"] or not peer["own_strict"] or peer["peer"]:
                continue
            right = actual["tokens"]
            at = next((j for j,(u,v) in enumerate(zip(mixed["tokens"], right)) if u != v), None)
            if at is not None and at < 6:
                found.append({"id": i, "family": r["family"], "style": r["style"], "donor": donor, "position": at,
                              "mixed_token": mixed["tokens"][at], "teacher_token": right[at]})
    result = {"protocol_sha256": sha(LOCK), "n": len(q), "roles": totals, "eligible_exact_prefix_candidates": found}
    write_json(MATCH, result)
    print(result, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "run", "stats"))
    cli.add_argument("--role", choices=panel.ROLES)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "run":
        run(args.role, args.device)
    else:
        stats()
