"""Persist each unchanged reciprocal-handoff scoring group before moving on."""

import argparse
from pathlib import Path

from drydistill.olmo_prefix_splice import Splice
from scripts import audit_olmo31_reciprocal_handoff as audit
from scripts.ifeval_run import sha, verify, write_json


def checkpoint(role, stage, group, p, run):
    file = audit.WORK / f"{role}_{stage}_{group}.json"
    proof = audit.REPORT / f"{role}_{stage}_{group}_resume.json"
    scope = sha(audit.LOCK if stage.startswith("origin") else audit.MATCH)
    if proof.exists():
        stamp = audit.archive.old.READ(proof)
        if stamp["provenance"] != scope or stamp["model"] != p["models"][role]:
            raise ValueError("A restart would mix case protocols or model checkpoints")
        verify(file, stamp["sha256"])
        return audit.archive.old.READ(file)
    result = run()
    audit.probe.safety.reserved.write_private(file, result)
    write_json(proof, {"provenance": scope, "model": p["models"][role], "sha256": sha(file),
                       "runner_sha256": sha(Path(__file__))})
    return result


def origins(role, p, net, tok):
    cases = audit.archive.old.READ(audit.CASES)
    output = {}
    for domain in ("code", "math"):
        group = f"novel_{domain}"
        rows = [q for q in cases if q["domain"] == domain]
        audit.check_tokenizer(tok, rows)

        def run(rows=rows, group=group):
            result = {}
            for i in range(0, len(rows), p["batch"]):
                subset = rows[i:i+p["batch"]]

                def one_packet(subset=subset):
                    return audit.generation(net, tok, group, subset, p)

                result.update(checkpoint(role, "origin_packet", f"{group}_{i}", p, one_packet))
            return result

        output[group] = checkpoint(role, "origins", group, p, run)
    raw = audit.WORK / f"{role}_origins.json"
    audit.probe.safety.reserved.write_private(raw, output)
    write_json(audit.REPORT / f"{role}_origins.json", {"protocol_sha256": sha(audit.LOCK), "path": str(raw),
                    "sha256": sha(raw), "role": role, "model": p["models"][role]})


def cross(role, p, net, tok):
    audit.admit()
    selected = audit.archive.old.READ(audit.PRIVATE)
    output = {}
    for group, rows in selected.items():
        cases = [q["case"] for q in rows]
        audit.check_tokenizer(tok, cases)
        output[group] = {}
        for donor in audit.ROLES if cases else ():
            def run(group=group, rows=rows, cases=cases, donor=donor):
                splices = {q["case"]["id"]: Splice((), q["natural"][role]["tokens"][0], tuple(q["prefixes"][donor]))
                           for q in rows}
                found = audit.generation(net, tok, group, cases, p, splices)
                for r in rows:
                    key = r["case"]["id"]
                    prefix = r["prefixes"][donor]
                    if found[key]["applied"] != prefix or found[key]["tokens"][:len(prefix)] != prefix:
                        raise ValueError(f"Nonmatching native handoff for {role}/{key}/{donor}")
                return found

            output[group][donor] = checkpoint(role, "cross", f"{group}_{donor}", p, run)
    raw = audit.WORK / f"{role}_handoff.json"
    audit.probe.safety.reserved.write_private(raw, output)
    write_json(audit.REPORT / f"{role}_handoff.json", {"protocol_sha256": sha(audit.LOCK),
                    "cohort_sha256": sha(audit.MATCH), "path": str(raw), "sha256": sha(raw),
                    "model": p["models"][role]})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("origins", "cross"))
    cli.add_argument("--role", required=True, choices=audit.ROLES)
    cli.add_argument("--device", default="cuda:0")
    args = cli.parse_args()
    p = audit.freeze()
    net, tok = audit.open_model(args.role, args.device, p)
    if args.stage == "origins":
        origins(args.role, p, net, tok)
    else:
        cross(args.role, p, net, tok)
