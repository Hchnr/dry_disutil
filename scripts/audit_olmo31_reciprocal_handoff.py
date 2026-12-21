"""Two-way native continuation of identical histories from the two intact teachers."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import Splice, SpliceDecoder
from scripts import audit_olmo31_winning_prefix_splice as archive
from scripts import olmo31_reciprocal_handoff_cases as author
from scripts.ifeval_run import sha, verify, write_json

probe = archive.old.linear.controls.panel.probe
BASE = archive.old.BASE
REPORT = archive.REPORT.with_name("reciprocal_late_handoff")
WORK = archive.WORK.with_name("reciprocal_late_handoff")
LOCK, CASES = REPORT / "protocol.json", WORK / "novel.json"
MATCH, PRIVATE = REPORT / "cohorts.json", WORK / "handoff_rows.json"
ROLES = ("math31", "code")
ARCHIVE_GROUPS = ("math_canonical", "code_closed")
HORIZON = {"math": 48, "code": 32}
NOVEL_BUDGET = {"math": 1536, "code": 1024}
BATCH = 8


def order(text):
    return hashlib.sha256(f"reciprocal-late-handoff-20261221/{text}".encode()).digest()


def freeze():
    if LOCK.exists():
        p = archive.old.READ(LOCK)
        for f, v in p["pins"].items():
            verify(f, v)
        verify(CASES, p["case_sha256"])
        return p
    old = archive.old.READ(archive.LOCK)
    models = {r: old["sources"][r] for r in ROLES}
    tok = Tokenizer.from_file(str(Path(models["math31"]["path"]) / "tokenizer.json"))
    rows = sorted(author.math_rows() + author.code_rows(), key=lambda q: order(q["id"]))
    for q in rows:
        if probe.safety.outside_scope(q["question"]):
            raise ValueError(f"One new question is outside ordinary arithmetic or pure programming: {q['id']}")
        q["input_ids"] = tok.encode(q["prompt"], add_special_tokens=False).ids
        if q["domain"] == "code":
            if len(q["tests"]) != 10 or not BASE.program_score(q, q["reference"])[0]:
                raise ValueError(f"The isolated reference failed for {q['id']}")
            del q["reference"]
    old_cases = archive.old.READ(archive.old.CASES)
    old_inputs = {tuple(q["input_ids"]) for seq in old_cases.values() for q in seq}
    now = {tuple(q["input_ids"]) for q in rows}
    if len(now) != 24 or old_inputs & now:
        raise ValueError("Novel input inventory is not 24 distinct non-archive cases")
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    probe.safety.reserved.write_private(CASES, rows)
    paths = (Path(__file__), Path(author.__file__), archive.LOCK, archive.old.LOCK, archive.old.CASES,
             Path("src/drydistill/olmo_fixed_shape_decode.py"), Path("src/drydistill/olmo_prefix_splice.py"),
             Path("src/drydistill/code_test.py"), Path("src/drydistill/_isolated_python.py"))
    p = {"pins": {str(f): sha(f) for f in paths}, "case_sha256": sha(CASES), "models": models,
         "parameters": old["parameters"], "stops": old["stops"], "batch": BATCH,
         "horizons": HORIZON, "novel_limits": NOVEL_BUDGET, "archive_limits": old["limits"],
         "groups": ARCHIVE_GROUPS, "novel_sizes": {"math": 12, "code": 12}, "limit_per_winner": 4,
         "scope": "Separate read-only public already scored archive and 24 de novo seeded-before-scores tasks. "
                  "For each asymmetry, freeze which intact teacher naturally passed first. The two history prefixes "
                  "have the same fixed token length and neither supplies an already passing solution. "
                  "Each intact teacher continues each exact token history with its native cache, same budget and no "
                  "extra prompt. Require both unforced-history diagonals to match physical native token and stop output. "
                  "No artifact may be selected from archived outcomes or sparse novel cases.",
         "axes": "At least three independent fully replayed novel asymmetries across domains are required for a "
                 "directional same-budget physical proposal. Separate recipient rescued by opposite prefix from original "
                 "winner succeeding on the original losing prefix. No nonstandard dual-model inference is reported as "
                 "a fused checkpoint."}
    write_json(LOCK, p)
    return p


def check_tokenizer(tok, cases):
    if any(q["input_ids"] != tok.encode(q["prompt"], add_special_tokens=False).ids for q in cases):
        raise ValueError("Different intact model input token coordinates")


def grade(case, group, text, finish):
    if group.startswith("novel_"):
        correct, detail = BASE.score(case["domain"], case, text)
        return {"correct": bool(correct), "strict": bool(correct and finish == "eos"), "detail": detail}
    out = archive.old.judge(group, case, text)
    return out | {"strict": out["correct"] and finish == "eos"}


def field(group):
    return "correct" if group.startswith("code") else "strict"


def layout(group, p):
    if group.startswith("novel"):
        domain = group.rsplit("_", 1)[-1]
        plan = [q for q in archive.old.READ(CASES) if q["domain"] == domain]
        cap = p["novel_limits"][domain]
    else:
        plan = archive.old.READ(archive.old.CASES)[group]
        cap = p["archive_limits"][group]
    width = ((max(len(q["input_ids"]) for q in plan) + 63) // 64) * 64
    context = ((width + cap + 127) // 128) * 128
    return width, context, cap


@torch.inference_mode()
def generation(model, tok, group, rows, p, profiles=None):
    width, context, cap = layout(group, p)
    observed = {}
    stop = archive.generation.early_stop if group == "code_completion" else lambda *_: False
    with decoder_layer_rope(), ThreadPoolExecutor(6) as judges:
        dec = SpliceDecoder(model, batch=p["batch"], physical_batch=p["batch"], max_prompt=width, context=context)
        for start in range(0, len(rows), p["batch"]):
            block = rows[start:start+p["batch"]]
            specs = [profiles[q["id"]] if profiles else Splice() for q in block]
            dec.register_splices(specs)
            splices = {q["id"]: s for q,s in zip(block,specs,strict=True)}
            witness = BASE.common.WitnessTokenizer(tok)
            jobs = [(q, q["input_ids"], cap) for q in block]
            pending = []
            for q,text,count,finish in dec.generate(jobs, p["stops"], witness, stop):
                tokens = list(witness.ids)
                if count != len(tokens) or tok.decode(tokens, skip_special_tokens=False) != text:
                    raise ValueError("Handoff response differs from its native tokens")
                splice = splices[q["id"]]
                record = {"tokens": tokens, "finish": finish, "applied": splice.applied,
                          "native_margins": splice.margins}
                pending.append((q["id"], record, judges.submit(grade, q, group, text, finish)))
            for ident, record, scored in pending:
                observed[ident] = record | scored.result()
            print(group, "rows", len(observed), "/", len(rows), "cross" if profiles else "native", flush=True)
    return observed


def open_model(role, device, p):
    spec = p["models"][role]
    root = Path(spec["path"])
    for f, digest in spec["shards"].items():
        verify(root / f, digest)
    net = BASE.common.load_model(root, device)
    if sum(t.numel() for t in net.parameters()) != p["parameters"]:
        raise ValueError("A handoff model changed the checkpoint parameter class")
    return net, Tokenizer.from_file(str(root / "tokenizer.json"))


def origins(role, device):
    p = freeze()
    net, tok = open_model(role, device, p)
    all_rows = archive.old.READ(CASES)
    all_cases = {}
    for domain in ("code", "math"):
        rows = [q for q in all_rows if q["domain"] == domain]
        check_tokenizer(tok, rows)
        key = f"novel_{domain}"
        all_cases[key] = generation(net, tok, key, rows, p)
    raw = WORK / f"{role}_origins.json"
    probe.safety.reserved.write_private(raw, all_cases)
    write_json(REPORT / f"{role}_origins.json", {"protocol_sha256": sha(LOCK), "path": str(raw),
                                                 "sha256": sha(raw), "role": role, "model": p["models"][role]})


def load_novel(p):
    result, pins = {}, {}
    for role in ROLES:
        proof = REPORT / f"{role}_origins.json"
        receipt = archive.old.READ(proof)
        verify(LOCK, receipt["protocol_sha256"])
        verify(receipt["path"], receipt["sha256"])
        if receipt["model"] != p["models"][role]:
            raise ValueError("One novel origin uses the wrong checkpoint")
        result[role] = archive.old.READ(receipt["path"])
        pins[str(proof)] = sha(proof)
    return result, pins


def load_archive(p):
    result, pins = {r: {} for r in ROLES}, {}
    for role in ROLES:
        for group in ARCHIVE_GROUPS:
            proof = archive.old.REPORT / f"{role}_{group}.json"
            receipt = archive.old.READ(proof)
            verify(archive.old.LOCK, receipt["protocol_sha256"])
            verify(receipt["raw"], receipt["raw_sha256"])
            if receipt["model"] != p["models"][role]:
                raise ValueError("One archive origin uses the wrong checkpoint")
            result[role][group] = {r["id"]: r for r in archive.old.READ(receipt["raw"])["rows"]}
            pins[str(proof)] = sha(proof)
    return result, pins


def admit():
    p = freeze()
    if MATCH.exists():
        q = archive.old.READ(MATCH)
        verify(LOCK, q["protocol_sha256"])
        verify(PRIVATE, q["sha256"])
        for f, v in q["origins"].items():
            verify(f, v)
        return q
    a, pins = load_novel(p)
    b, extra = load_archive(p)
    groups = {group: archive.old.READ(archive.old.CASES)[group] for group in ARCHIVE_GROUPS}
    cases = archive.old.READ(CASES)
    groups |= {f"novel_{domain}": [q for q in cases if q["domain"] == domain] for domain in ("math", "code")}
    tok = Tokenizer.from_file(str(Path(p["models"]["math31"]["path"]) / "tokenizer.json"))
    out, found = {}, {}
    for group, rows in groups.items():
        source = a if group.startswith("novel") else b
        domain = "math" if "math" in group else "code"
        horizon = p["horizons"][domain]
        counts = {r: 0 for r in ROLES}
        dropped = {"initially_tied": 0, "scope": 0, "prefix_unusable": 0, "eligible": 0}
        out[group] = []
        for case in sorted(rows, key=lambda q: order(group + "/" + q["id"])):
            key = case["id"]
            if probe.safety.outside_scope(case["question"]):
                dropped["scope"] += 1
                continue
            outputs = {r: source[r][group][key] for r in ROLES}
            wins = [r for r in ROLES if outputs[r][field(group)]]
            if len(wins) != 1:
                dropped["initially_tied"] += 1
                continue
            first = wins[0]
            if any(len(x["tokens"]) <= horizon for x in outputs.values()):
                dropped["prefix_unusable"] += 1
                continue
            prefixes = {r: x["tokens"][:horizon] for r,x in outputs.items()}
            if prefixes[ROLES[0]] == prefixes[ROLES[1]] or any(
                    grade(case, group, tok.decode(prefix, skip_special_tokens=False), "length")["correct"]
                    for prefix in prefixes.values()):
                dropped["prefix_unusable"] += 1
                continue
            dropped["eligible"] += 1
            if counts[first] >= p["limit_per_winner"]:
                continue
            counts[first] += 1
            out[group].append({"case": case, "prefixes": prefixes, "natural": outputs, "winner": first})
        found[group] = {"source": len(rows), "counts": counts, "inventory": dropped}
    probe.safety.reserved.write_private(PRIVATE, out)
    q = {"protocol_sha256": sha(LOCK), "sha256": sha(PRIVATE), "origins": pins | extra, "groups": found}
    write_json(MATCH, q)
    print(q["groups"], flush=True)
    return q


def run_intervention(role, device):
    p = freeze()
    admit()
    pieces = archive.old.READ(PRIVATE)
    net, tok = open_model(role, device, p)
    all_groups = {}
    for group, rows in pieces.items():
        cases = [q["case"] for q in rows]
        if not cases:
            all_groups[group] = {}
            continue
        check_tokenizer(tok, cases)
        cells = {}
        for origin in ROLES:
            specs = {q["case"]["id"]: Splice((), q["natural"][role]["tokens"][0], tuple(q["prefixes"][origin]))
                     for q in rows}
            data = generation(net, tok, group, cases, p, specs)
            for q in rows:
                key = q["case"]["id"]
                expected = q["prefixes"][origin]
                out = data[key]
                if out["applied"] != expected or out["tokens"][:len(expected)] != expected:
                    raise ValueError(f"The exact forced history did not reproduce for {role}/{key}/{origin}")
            cells[origin] = data
        all_groups[group] = cells
    raw = WORK / f"{role}_handoff.json"
    probe.safety.reserved.write_private(raw, all_groups)
    write_json(REPORT / f"{role}_handoff.json", {"protocol_sha256": sha(LOCK), "cohort_sha256": sha(MATCH),
                                                 "path": str(raw), "sha256": sha(raw), "model": p["models"][role]})


def report():
    p = freeze()
    q = admit()
    actual = {}
    for role in ROLES:
        proof = archive.old.READ(REPORT / f"{role}_handoff.json")
        verify(LOCK, proof["protocol_sha256"])
        verify(MATCH, proof["cohort_sha256"])
        verify(proof["path"], proof["sha256"])
        if proof["model"] != p["models"][role]:
            raise ValueError("The handoff receipt changed the physical teacher")
        actual[role] = archive.old.READ(proof["path"])
    groups, retained = {}, []
    for group, cases in archive.old.READ(PRIVATE).items():
        cat = {}
        for row in cases:
            i, winner = row["case"]["id"], row["winner"]
            loser = next(x for x in ROLES if x != winner)
            same = all(all(actual[r][group][r][i][k] == row["natural"][r][k]
                           for k in ("tokens", "correct", "strict", "finish")) for r in ROLES)
            cross = {f"{r}_continues_{other}": actual[r][group][other][i][field(group)]
                     for (r,other) in ((winner,loser), (loser,winner))}
            native = {r: row["natural"][r][field(group)] for r in ROLES}
            event = {"id": i, "group": group, "winner": winner, "native": native, "cross": cross, "both_exact": same,
                     "loser_recovers": bool(cross[f"{loser}_continues_{winner}"]),
                     "winner_survives": bool(cross[f"{winner}_continues_{loser}"])}
            if same:
                retained.append(event)
            cat[i] = event
        groups[group] = cat
    disposition = {}
    for dataset in ("novel", "archive"):
        block = [r for r in retained if r["group"].startswith("novel") == (dataset == "novel")]
        disposition[dataset] = {
            "same_history": len(block),
            "portable_only": sum(r["loser_recovers"] and not r["winner_survives"] for r in block),
            "continuation_only": sum(not r["loser_recovers"] and r["winner_survives"] for r in block),
            "both_cross_pass": sum(r["loser_recovers"] and r["winner_survives"] for r in block),
            "neither_cross_pass": sum(not r["loser_recovers"] and not r["winner_survives"] for r in block),
        }
    d = {"protocol_sha256": sha(LOCK), "cohort_sha256": sha(MATCH), "counts": q["groups"],
         "verified_cross_categories": disposition, "rows": groups}
    write_json(REPORT / "result.json", d)
    print(disposition, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "origins", "admit", "cross", "report"))
    cli.add_argument("--role", choices=ROLES)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "origins":
        origins(args.role, args.device)
    elif args.action == "admit":
        admit()
    elif args.action == "cross":
        run_intervention(args.role, args.device)
    else:
        report()
