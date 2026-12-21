"""Audit the partial-fence escape in the incomplete-body intervention."""

import argparse
import fcntl
import re
from pathlib import Path
from unittest.mock import patch

from scripts import eval_olmo31_completion_phase as phase
from scripts.ifeval_run import sha, verify, write_json

REPORT = phase.REPORT / "partial_fence_control"
WORK = phase.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
PARTIAL = re.compile(r"(?m)^[ \t]*" + chr(96) + r"{1,2}[ \t\r\n]*\Z")


class BoundaryDecoder(phase.ConditionalDecoder):
    def closes_incomplete_block(self, previous, candidate):
        if super().closes_incomplete_block(previous, candidate):
            return True
        if candidate not in self.fence_lookup or not previous or previous[0] != self.target:
            return False
        prefix = self.tok.decode(previous, skip_special_tokens=False)
        header = phase.HEADER.match(prefix)
        if not header or phase.CLOSING.search(prefix, header.end()):
            return False
        extra = self.tok.decode([*previous, candidate], skip_special_tokens=False)
        partial = PARTIAL.search(extra, header.end())
        return bool(partial and not phase.has_function_body(extra[header.end():partial.start()]))


def freeze():
    base, definition = phase.freeze()
    paths = (Path(__file__), phase.LOCK, phase.ROWS, *(
        phase.REPORT/f"conditional_deny_{v}.json" for v in definition["views"]))
    for f in paths[3:]:
        r = phase.READ(f)
        verify(phase.LOCK, r["protocol_sha256"])
        verify(r["raw"], r["sha256"])
    protocol = {"pins": {str(f): sha(f) for f in paths},
                "scope": "After observing partial fences and reranked EOS in the original diagnostic, "
                         "also reject line-start partial fences before a valid function body. No EOS is "
                         "masked and no token is supplied. Keep test wording and outcome definitions unchanged."}
    if LOCK.exists() and phase.READ(LOCK) != protocol:
        raise ValueError("The partial fence diagnostic changed")
    if not LOCK.exists():
        REPORT.mkdir(exist_ok=True)
        WORK.mkdir(exist_ok=True, mode=0o700)
        write_json(LOCK, protocol)
    return base, definition


def report(base, definition):
    saved = {}
    for view in definition["views"]:
        f = REPORT / f"conditional_deny_{view}.json"
        rec = phase.READ(f)
        verify(LOCK, rec["protocol_sha256"])
        verify(rec["raw"], rec["sha256"])
        data = phase.READ(rec["raw"])
        replaced_eos = {q["id"] for q in data if any(new in base["stops"] for _, _, new, _ in q["changes"])}
        saved[view] = {
            "raw": rec["raw"], "sha256": rec["sha256"],
            "execution": sum(q["correct"] for q in data),
            "early_closure": sum(q["early_close"] for q in data),
            "joint": sum(q["strict_format"] and q["strict"] for q in data),
            "nonreranked_joint": sum(q["strict_format"] and q["strict"] and q["id"] not in replaced_eos for q in data),
            "edited_stop_ids": sorted(replaced_eos),
            "triggers": sum(q["triggers"] for q in data),
        }
    write_json(REPORT/"outcome.json", {"protocol_sha256": sha(LOCK), "results": saved})
    print(saved, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    base, definition = freeze()
    lease = phase.study.EVAL.fit.CORE.old.OLD.linear.WORK.parent/f"cuda{args.gpu}.lease"
    with lease.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        with patch.multiple(phase, REPORT=REPORT, WORK=WORK, LOCK=LOCK, ConditionalDecoder=BoundaryDecoder):
            phase.run(base, definition, "conditional_deny", args.gpu)
    report(base, definition)
