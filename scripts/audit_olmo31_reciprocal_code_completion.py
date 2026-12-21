"""Use the same new functions with their established native code-completion interface."""

import argparse
from pathlib import Path

from tokenizers import Tokenizer

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_reciprocal_handoff as audit
from scripts.ifeval_run import sha, verify, write_json

REPORT = audit.REPORT / "native_code_completion"
WORK = audit.WORK / "native_code_completion"
LOCK, CASES, MATCH = REPORT / "protocol.json", WORK / "cases.json", REPORT / "cohorts.json"
PRIVATE = WORK / "cohort_rows.json"
GROUP = "code_completion"


def freeze():
    p = audit.freeze()
    if LOCK.exists():
        q = audit.archive.old.READ(LOCK)
        for file, hash_value in q["pins"].items():
            verify(file, hash_value)
        verify(CASES, q["cases_sha256"])
        return q
    previous = audit.archive.old.READ(audit.CASES)
    refs = {q["id"]: q["reference"] for q in audit.author.code_rows()}
    tok = Tokenizer.from_file(str(Path(p["models"]["math31"]["path"]) / "tokenizer.json"))
    decided = []
    for q in previous:
        if q["domain"] != "code":
            continue
        header = refs[q["id"]].splitlines()[0]
        body = f'{header}\n    """{q["question"]}"""\n'
        row = q | {"question": body, "prompt": body, "task": "humaneval",
                   "input_ids": tok.encode(body, add_special_tokens=False).ids}
        if len(row["input_ids"]) > audit.layout(GROUP, p)[0]:
            raise ValueError("Completion prompt exceeds the archived native entry shape")
        reference_body = refs[q["id"]].partition("\n")[2]
        if not audit.archive.generation.score(row, reference_body)["correct"]:
            raise ValueError("The native completion reference failed the identical assertions")
        decided.append(row)
    REPORT.mkdir(exist_ok=True, parents=True)
    WORK.mkdir(exist_ok=True, parents=True)
    audit.probe.safety.reserved.write_private(CASES, decided)
    pins = (Path(__file__), audit.LOCK, audit.CASES, Path(audit.__file__), Path(audit.author.__file__))
    q = {"pins": {str(q): sha(q) for q in pins}, "cases_sha256": sha(CASES), "n": len(decided), "horizon": p["horizons"]["code"],
         "scope": "Prelock all same twelve authored function specifications and hidden assertions after the closed-interface "
                  "phase failed to expose any new strict code asymmetries. Use native def+docstring completion, the "
                  "previously frozen 512-token archive completion cap, standard code-boundary stop and actual execution. "
                  "Reuse the predetermined 32-token crossover cut. No physical candidate or selected role is changed."}
    write_json(LOCK, q)
    return q


def persist(role, phase, data, p):
    file = WORK / f"{role}_{phase}.json"
    audit.probe.safety.reserved.write_private(file, data)
    write_json(REPORT / f"{role}_{phase}.json", {"protocol_sha256": sha(LOCK), "model": p["models"][role],
                                               "path": str(file), "sha256": sha(file)})


def load(role, phase, p):
    doc = audit.archive.old.READ(REPORT / f"{role}_{phase}.json")
    verify(LOCK, doc["protocol_sha256"])
    verify(doc["path"], doc["sha256"])
    if doc["model"] != p["models"][role]:
        raise ValueError("Completion artifact has the wrong parameter source")
    return audit.archive.old.READ(doc["path"])


def native(role, device):
    freeze()
    p = audit.freeze()
    net, tok = audit.open_model(role, device, p)
    rows = audit.archive.old.READ(CASES)
    audit.check_tokenizer(tok, rows)
    data = audit.generation(net, tok, GROUP, rows, p)
    persist(role, "natural", data, p)
    print(role, "native exact execution", sum(q["correct"] for q in data.values()), "/", len(data), flush=True)


def selected():
    q = freeze()
    p = audit.freeze()
    if MATCH.exists():
        d = audit.archive.old.READ(MATCH)
        verify(LOCK, d["protocol_sha256"])
        verify(PRIVATE, d["sha256"])
        return audit.archive.old.READ(PRIVATE)
    out = []
    tapes = {r: load(r, "natural", p) for r in audit.ROLES}
    tok = Tokenizer.from_file(str(Path(p["models"]["math31"]["path"]) / "tokenizer.json"))
    for case in audit.archive.old.READ(CASES):
        key = case["id"]
        natural = {r: tapes[r][key] for r in audit.ROLES}
        winners = [r for r in audit.ROLES if natural[r]["correct"]]
        if len(winners) != 1:
            continue
        prefixes = {r: x["tokens"][:q["horizon"]] for r,x in natural.items()}
        if any(len(x["tokens"]) <= q["horizon"] for x in natural.values()):
            continue
        if prefixes[audit.ROLES[0]] == prefixes[audit.ROLES[1]] or any(
                audit.grade(case, GROUP, tok.decode(v, skip_special_tokens=False), "length")["correct"]
                for v in prefixes.values()):
            continue
        out.append({"case": case, "winner": winners[0], "native": natural, "prefixes": prefixes})
    audit.probe.safety.reserved.write_private(PRIVATE, out)
    write_json(MATCH, {"protocol_sha256": sha(LOCK), "sha256": sha(PRIVATE), "n": len(out)})
    print("retained conditional native completion origins", len(out), flush=True)
    return out


def cross(role, device):
    p = audit.freeze()
    rows = selected()
    if not rows:
        persist(role, "handoff", {}, p)
        return
    net, tok = audit.open_model(role, device, p)
    raw = {}
    for r in audit.ROLES:
        splices = {q["case"]["id"]: Splice((), q["native"][role]["tokens"][0], tuple(q["prefixes"][r])) for q in rows}
        raw[r] = audit.generation(net, tok, GROUP, [q["case"] for q in rows], p, splices)
        for q in rows:
            i = q["case"]["id"]
            if raw[r][i]["applied"] != q["prefixes"][r] or raw[r][i]["tokens"][:len(q["prefixes"][r])] != q["prefixes"][r]:
                raise ValueError("Nonmatching native completion history")
    persist(role, "handoff", raw, p)


def report():
    q = freeze()
    p = audit.freeze()
    items = selected()
    outputs = {r: load(r, "handoff", p) for r in audit.ROLES}
    initial = {r: load(r, "natural", p) for r in audit.ROLES}
    out = []
    for item in items:
        winner = item["winner"]
        loser = next(r for r in audit.ROLES if r != winner)
        i = item["case"]["id"]
        eligible = all(all(outputs[r][r][i][k] == item["native"][r][k] for k in ("tokens", "finish", "correct", "strict"))
                       for r in audit.ROLES)
        out.append({"id": i, "winner": winner, "both_own_replayed": eligible,
                    "loser_recovers": outputs[loser][winner][i]["correct"],
                    "winner_survives": outputs[winner][loser][i]["correct"]})
    record = {"protocol_sha256": sha(LOCK), "selection_sha256": sha(MATCH), "n": q["n"],
              "actual_full_code": {r: sum(x["correct"] for x in data.values()) for r,data in initial.items()},
              "paired_different_natural": sum(initial["math31"][i]["correct"] != initial["code"][i]["correct"] for i in initial["math31"]),
              "crossover": out}
    write_json(REPORT / "result.json", record)
    print(record, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "native", "select", "cross", "stats"))
    cli.add_argument("--role", choices=audit.ROLES)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    if args.action == "freeze":
        freeze()
        print(sha(LOCK))
    elif args.action == "native":
        native(args.role, args.device)
    elif args.action == "select":
        selected()
    elif args.action == "cross":
        cross(args.role, args.device)
    else:
        report()
