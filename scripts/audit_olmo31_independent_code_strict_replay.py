"""Repeat score-only checks of distinct strict-passing programs."""

from collections import Counter
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from scripts import audit_olmo31_independent_code_score_replay as scorer
from scripts import eval_olmo31_independent_compact_code as source
from scripts.ifeval_run import sha, write_json

LOCK = source.REPORT / "strict_program_replay_protocol.json"
OUT = source.REPORT / "strict_program_replay.json"
TRIALS = 8


def freeze(plan):
    book = source.READ(source.ROWS)
    base = Path(plan["models"][source.PRIMARY[0]]["path"])
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    groups, pins = {}, {}
    for role in source.ROLES:
        for view, rows in book.items():
            for offset in range(0, len(rows), plan["batch"]):
                batch = rows[offset:offset+plan["batch"]]
                ids = [q["id"] for q in batch]
                judged = {q["id"]: q for q in source.read_packet(plan, role, view, offset, ids)}
                receipt, _ = source.packet(role, view, offset)
                pins[str(receipt)] = sha(receipt)
                for case in batch:
                    raw = judged[case["id"]]
                    if not raw["joint"]:
                        continue
                    text = tok.decode(raw["tokens"], skip_special_tokens=False)
                    if raw["finish"] != "eos" or not source.fmt.matching_format("fenced", text):
                        raise ValueError("A strict passage is missing its original contract")
                    digest = scorer.digest_bytes(scorer.scorer_input(case, text))
                    program = groups.setdefault((case["id"], digest), (case, text, []))
                    program[2].append({"role": role, "view": view})
    info = [{"id": key[0], "checker_input_sha256": key[1], "observations": x[2]} for key, x in groups.items()]
    protocol = {"pins": pins | {str(p): sha(p) for p in (source.LOCK, source.ROWS, scorer.LOCK,
                 Path(scorer.__file__), Path(__file__))}, "trials": TRIALS, "programs": info,
                "scope": "Every archived joint pass, deduplicated by task ID and exact extracted program plus "
                         "test bytes. Replay only the same native judge on the unchanged isolated runner; "
                         "preserve original receipts and summary counts."}
    if LOCK.exists():
        if source.READ(LOCK) != protocol:
            raise ValueError("Strict program replay protocol changed")
    else:
        write_json(LOCK, protocol)
    return protocol, groups


def replay(plan, groups):
    resolved = []
    for q in plan["programs"]:
        case, text, _ = groups[q["id"], q["checker_input_sha256"]]
        trials = []
        for _ in range(plan["trials"]):
            trace = scorer.Trace(q["checker_input_sha256"])
            with patch.object(scorer.code_test, "subprocess", trace):
                grade = source.native.official.judge("code_closed", case, text)
            trials.append(grade | trace.receipt)
        counts = Counter(r["verdict"] for r in trials)
        resolved.append(q | {"verdicts": dict(counts), "all_pass": counts["pass"] == plan["trials"],
                             "trials": trials})
    n = sum(q["all_pass"] for q in resolved)
    write_json(OUT, {"protocol_sha256": sha(LOCK), "unique_programs": len(resolved),
                     "archived_strict_observations": sum(len(q["observations"]) for q in resolved),
                     "all_pass_programs": n, "programs": resolved})
    print(sha(LOCK), len(resolved), n, flush=True)


if __name__ == "__main__":
    specification, programs = freeze(source.freeze())
    replay(specification, programs)
