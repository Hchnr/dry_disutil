"""Explain closed-loop failures without changing the full-program admission rules."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tokenizers import Tokenizer

from scripts import eval_olmo3_semantic_code_pairs as panel
from scripts.ifeval_run import sha, verify, write_json

LOCK = panel.REPORT / "assertion_parts_protocol.json"


def freeze():
    panel.freeze()
    if LOCK.exists():
        p = panel.probe.fit_read(LOCK)
        for f, digest in p["pins"].items():
            verify(f, digest)
        return p
    p = {"pins": {str(f): sha(f) for f in (Path(__file__), panel.LOCK, Path(panel.__file__),
                                             Path("src/drydistill/code_test.py"))},
         "scope": "Post-generation diagnosis only. Evaluate the unchanged already emitted programs on agreeing cases "
                  "and on the differing paired assertions. These narrower subsets never admit a semantic patch or "
                  "choose a weight, and do not override whole-suite execution results."}
    write_json(LOCK, p)
    return p


def grade(q, row, tok):
    text = tok.decode(row["tokens"], skip_special_tokens=False)
    same = [own for own, peer in zip(q["tests"], q["peer_tests"], strict=True) if own == peer]
    own_cut = [own for own, peer in zip(q["tests"], q["peer_tests"], strict=True) if own != peer]
    peer_cut = [peer for own, peer in zip(q["tests"], q["peer_tests"], strict=True) if own != peer]
    if (len(same), len(own_cut), len(peer_cut)) != (4, 6, 6):
        raise ValueError("Input partition does not agree with the paired visible outcome")
    return {name: panel.BASE.program_score(q | {"tests": tests}, text)[1]
            for name, tests in (("common", same), ("own_changed", own_cut), ("peer_changed", peer_cut))}


def run(style):
    freeze()
    plan = panel.freeze()
    all_rows = panel.prompts(style)
    findings, totals = {}, {}
    for role in panel.ROLES:
        output = panel.results(role, style)
        tok = Tokenizer.from_file(str(Path(plan["roles"][role]["path"]) / "tokenizer.json"))
        jobs = [(q, output[q["id"]], tok) for q in all_rows]
        with ThreadPoolExecutor(6) as pool:
            details = list(pool.map(lambda job: grade(*job), jobs))
        findings[role] = [{"id": r["id"]} | v for r, v in zip(all_rows, details, strict=True)]
        totals[role] = {"main_common_pass": sum(v["common"] == "pass" for v in details),
                        "own_changed_pass": sum(v["own_changed"] == "pass" for v in details),
                        "peer_changed_only": sum(v["peer_changed"] == "pass" and v["own_changed"] != "pass" for v in details),
                        "peer_only_on_changed_with_common_fail": sum(v["peer_changed"] == "pass" and v["own_changed"] != "pass"
                                                                    and v["common"] != "pass" for v in details)}
    path = panel.REPORT / f"{style}_assertion_parts.json"
    write_json(path, {"protocol_sha256": sha(LOCK), "full_suite_protocol_sha256": sha(panel.LOCK),
                      "style": style, "totals": totals, "rows": findings})
    print(style, totals, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("style", choices=("first", "rewrite"))
    args = cli.parse_args()
    run(args.style)
