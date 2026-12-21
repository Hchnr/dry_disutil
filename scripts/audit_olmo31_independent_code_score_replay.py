"""Audit identical generated output and replay only discrepant isolated score inputs."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import itertools
import json
from pathlib import Path
from unittest.mock import patch

from tokenizers import Tokenizer

from drydistill import code_test
from scripts import eval_olmo31_independent_compact_code as source
from scripts.ifeval_run import sha, write_json

LOCK = source.REPORT / "score_replay_protocol.json"
OUT = source.REPORT / "identical_token_scoring.json"
TRIALS = 32


def digest_bytes(blob):
    return sha256(blob).hexdigest()


def scorer_input(row, text):
    body = text.rsplit("</think>", 1)[-1]
    blocks = source.native.official.BASE.FENCED.findall(body)
    return json.dumps([blocks[-1].strip() if blocks else body.strip(), row["tests"]]).encode()


def inventory(plan):
    roles = source.ROLES
    registry = source.READ(source.ROWS)
    spec = Path(plan["models"][roles[0]]["path"])
    token = Tokenizer.from_file(str(spec / "tokenizer.json"))
    pairwise = defaultdict(Counter)
    mismatches, inputs, pins = [], {}, {}
    for group, rows in registry.items():
        for start in range(0, len(rows), plan["batch"]):
            pack = rows[start:start+plan["batch"]]
            keys = [q["id"] for q in pack]
            outputs = {}
            for role in roles:
                outputs[role] = {q["id"]: q for q in source.read_packet(plan, role, group, start, keys)}
                file, _ = source.packet(role, group, start)
                pins[str(file)] = sha(file)
            for case in pack:
                key = case["id"]
                variants = {role: out[key] for role, out in outputs.items()}
                texts = {role: token.decode(r["tokens"], skip_special_tokens=False) for role, r in variants.items()}
                by_content = defaultdict(list)
                for role, r in variants.items():
                    exact_format = source.fmt.matching_format("fenced", texts[role])
                    if (r["single_python_block"] != exact_format or
                        r["strict"] != (r["correct"] and r["finish"] == "eos") or
                        r["joint"] != (r["strict"] and exact_format)):
                        raise ValueError("An original scoring receipt is not internally consistent")
                    by_content[texts[role]].append(role)
                for left, right in itertools.combinations(roles, 2):
                    prefix = f"{left}_vs_{right}"
                    a, b = variants[left], variants[right]
                    pairwise[prefix]["task_prompt_pairs"] += 1
                    if a["tokens"] == b["tokens"]:
                        pairwise[prefix]["same_tokens"] += 1
                        pairwise[prefix]["same_tokens_and_finish"] += a["finish"] == b["finish"]
                    if texts[left] == texts[right]:
                        pairwise[prefix]["same_decoded_bytes"] += 1
                        pairwise[prefix]["same_decoded_verdict_mismatches"] += a["verdict"] != b["verdict"]
                        pairwise[prefix]["same_decoded_correct_mismatches"] += a["correct"] != b["correct"]
                        pairwise[prefix]["same_decoded_joint_mismatches"] += a["joint"] != b["joint"]
                for text, coincident in by_content.items():
                    r = {role: variants[role] for role in coincident}
                    if len({q["verdict"] for q in r.values()}) < 2 and len({q["correct"] for q in r.values()}) < 2:
                        continue
                    raw = scorer_input(case, text)
                    key_pair = group, key
                    inputs[key_pair] = case, text
                    prompt_sha = digest_bytes(json.dumps(case["input_ids"]).encode())
                    mismatches.append({"view": group, "id": key, "prompt_sha256": prompt_sha,
                        "decoded_bytes_sha256": digest_bytes(text.encode()),
                        "checker_input_sha256": digest_bytes(raw), "checker_input_bytes": len(raw),
                        "same_tokens": all(q["tokens"] == next(iter(r.values()))["tokens"] for q in r.values()),
                        "original": {role: {k: q[k] for k in
                                    ("correct", "verdict", "strict", "joint", "finish", "single_python_block")}
                                     for role, q in r.items()}})
    if len(pins) != 30:
        raise ValueError("The full three-arm baseline is required")
    return {k: dict(v) for k, v in pairwise.items()}, mismatches, inputs, pins


def freeze(plan):
    matches, mismatches, inputs, receipts = inventory(plan)
    paths = (source.LOCK, source.ROWS, Path(__file__).resolve(), Path(code_test.__file__),
             Path(source.native.official.__file__), Path(code_test.__file__).with_name("_isolated_python.py"))
    proposal = {"pins": {str(p): sha(p) for p in paths} | receipts, "comparison": matches,
                "mismatch_inputs": mismatches, "serial_replays_per_input": TRIALS,
                "scope": "Read every previously sealed packet for all three roles. Compare identical "
                         "decoded output bytes under the same task and exact prompt, separately recording "
                         "identical token sequences and finish reason. Freeze checker inputs before replay. "
                         "Repeat the same judge and unchanged isolated Python invocation serially. Record "
                         "process-level exit status, wall timeout, stderr, and current program score. "
                         "Original packets and primary joint scores remain accounting records."}
    if LOCK.exists():
        if source.READ(LOCK) != proposal:
            raise ValueError("An original packet or replay proposal was changed")
    else:
        write_json(LOCK, proposal)
    return proposal, inputs


class Trace:
    """Capture existing checker's launch result without changing the subprocess command."""

    def __init__(self, expected):
        self.api = code_test.subprocess
        self.expected = expected
        self.receipt = None

    def __getattr__(self, name):
        return getattr(self.api, name)

    def run(self, *args, **kwargs):
        if digest_bytes(kwargs["input"]) != self.expected:
            raise ValueError("Native judge passed different checker input bytes")
        try:
            process = self.api.run(*args, **kwargs)
        except self.api.TimeoutExpired:
            self.receipt = {"returncode": None, "wall_timeout": True, "stderr": ""}
            raise
        self.receipt = {"returncode": process.returncode, "wall_timeout": False,
                        "stderr": process.stderr.decode(errors="replace")[:300]}
        return process


def replay(plan, inputs):
    output = []
    for row in plan["mismatch_inputs"]:
        case, text = inputs[row["view"], row["id"]]
        trials = []
        for _ in range(plan["serial_replays_per_input"]):
            trace = Trace(row["checker_input_sha256"])
            with patch.object(code_test, "subprocess", trace):
                result = source.native.official.judge("code_closed", case, text)
            if trace.receipt is None:
                raise ValueError("The native isolated checker was not used")
            trials.append(result | trace.receipt)
        tally = Counter(q["verdict"] for q in trials)
        passed = sum(q["correct"] for q in trials)
        output.append({**row, "verdicts": dict(tally), "passed": passed, "trials": trials,
                       "repeat_joint_passes": passed if all(q["single_python_block"] and q["finish"] == "eos"
                                                           for q in row["original"].values()) else 0})
    write_json(OUT, {"replay_protocol_sha256": sha(LOCK), "comparison": plan["comparison"],
                     "identical_output_disagreements": output})
    for case in output:
        print(case["id"], case["view"], case["verdicts"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "replay"))
    opt = cli.parse_args()
    specification, fixtures = freeze(source.freeze())
    if opt.mode == "freeze":
        print(sha(LOCK), specification["comparison"], specification["mismatch_inputs"], flush=True)
    else:
        replay(specification, fixtures)
