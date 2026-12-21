"""Cold Code3.1 signature continuation on the existing independent function specifications."""

import argparse
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill import generation
from scripts import audit_olmo31_independent_code_score_replay as checker
from scripts import eval_olmo31_independent_code_teachers as teacher
from scripts.ifeval_run import sha, verify, write_json

source = teacher.source
REPORT = teacher.REPORT / "signature"
WORK = teacher.WORK / "signature"
LOCK = REPORT / "protocol.json"
ROWS = WORK / "rows.json"
REPLAY_LOCK = REPORT / "execution_replay_protocol.json"
ROLE = "code31"
GROUP = "code_completion"
CAP = 512


def freeze():
    parent = teacher.freeze()
    if LOCK.exists():
        p = source.READ(LOCK)
        verify(teacher.LOCK, p["teacher_protocol_sha256"])
        verify(ROWS, p["rows_sha256"])
        for q, digest in p["pins"].items():
            verify(q, digest)
        return p
    spec = parent["models"][ROLE]
    own = Tokenizer.from_file(str(Path(spec["path"]) / "tokenizer.json"))
    data = source.READ(source.ROWS)[source.GROUPS[0]]
    rows = [item | {"prompt": item["question"],
                    "input_ids": own.encode(item["question"], add_special_tokens=False).ids}
            for item in data]
    if len(rows) != 36 or len({tuple(q["input_ids"]) for q in rows}) != 36:
        raise ValueError("The signature oracle must use the same 36 distinct specs")
    width = (max(len(q["input_ids"]) for q in rows) + 63)//64*64
    shape = {"prompt_width": width, "cap": CAP, "context": (width + CAP + 127)//128*128}
    files = (teacher.LOCK, source.LOCK, source.ROWS, Path(__file__), Path(generation.__file__),
             Path(source.native.__file__), Path(source.native.official.__file__))
    evidence = {"pins": {str(p): sha(p) for p in files}, "teacher_protocol_sha256": sha(teacher.LOCK),
        "batch": parent["batch"], "stops": parent["stops"], "shape": {GROUP: shape}, "model": spec,
        "repeats": parent["repeat_execution"],
        "scope": "A separate original Code3.1 diagnostic on the same task IDs and hidden assertions. "
                 "Prompt is exactly the original function signature plus its docstring, with no new or forced "
                 "implementation tokens. Use the standard native code_completion boundary and executable scorer, "
                 "logging native EOS, convention-triggered stop and length cap independently. "
                 "Score-only audit uses the same isolated function assertions."}
    REPORT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True, mode=0o700)
    source.SAVE(ROWS, rows)
    write_json(LOCK, evidence | {"rows_sha256": sha(ROWS)})
    return source.READ(LOCK)


def paths(offset):
    f = f"signature_{offset:02d}.json"
    return REPORT / f, WORK / f


def read_packet(plan, offset, ids):
    packet, raw = paths(offset)
    r = source.READ(packet)
    verify(LOCK, r["protocol_sha256"])
    verify(raw, r["raw_sha256"])
    if r["raw"] != str(raw) or r["model"] != plan["model"]:
        raise ValueError("Signature packet has a different physical model")
    rows = source.READ(raw)
    if len(rows) != len(ids) or {q["id"] for q in rows} != set(ids):
        raise ValueError("Missing or extraneous signature scores")
    return rows


def pure_body(stub, content, entry):
    try:
        block = ast.parse(stub + content).body
    except SyntaxError:
        return False
    return bool(len(block) == 1 and isinstance(block[0], ast.FunctionDef)
                and block[0].name == entry and len(block[0].body) > 1)


@torch.inference_mode()
def run(plan, gpu):
    spec = plan["model"]
    root = Path(spec["path"])
    for f, digest in spec["shards"].items():
        verify(root / f, digest)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = source.native.official.BASE.common.load_model(root, device)
    if sum(p.numel() for p in model.parameters()) != teacher.PARAMETERS or any(
        p.dtype != torch.bfloat16 for p in model.parameters()
    ):
        raise ValueError("Signature arm did not cold-load the original BF16 Code3.1")
    rows = source.READ(ROWS)
    for offset in range(0, len(rows), plan["batch"]):
        ready = rows[offset:offset+plan["batch"]]
        ids = [q["id"] for q in ready]
        if any(tok.encode(q["prompt"], add_special_tokens=False).ids != q["input_ids"] for q in ready):
            raise ValueError("The cold teacher changed the signature inputs")
        receipt, raw = paths(offset)
        if receipt.exists():
            read_packet(plan, offset, ids)
            continue
        data = source.native.packet(model, tok, ready, plan, GROUP)
        m = {x["id"]: x for x in ready}
        for result in data:
            case = m[result["id"]]
            text = tok.decode(result["tokens"], skip_special_tokens=False)
            content = text.rsplit("</think>", 1)[-1]
            part = generation.CODE_END.split(content, maxsplit=1)[0]
            result["conventional_body"] = pure_body(case["question"], part, case["entry"])
            result["untouched_body"] = pure_body(case["question"], text, case["entry"])
            result["has_standard_boundary"] = bool(generation.CODE_END.search(content))
        source.SAVE(raw, data)
        write_json(receipt, {"protocol_sha256": sha(LOCK), "raw": str(raw), "raw_sha256": sha(raw), "model": spec})
        print(ROLE, GROUP, f"{offset+len(data)}/{len(rows)}", flush=True)


def compare(plan):
    rows = source.READ(ROWS)
    cases = {q["id"]: q for q in rows}
    data, pins = [], {}
    for i in range(0, len(rows), plan["batch"]):
        ids = [q["id"] for q in rows[i:i+plan["batch"]]]
        data.extend(read_packet(plan, i, ids))
        receipt, _ = paths(i)
        pins[str(receipt)] = sha(receipt)
    tok = Tokenizer.from_file(str(Path(plan["model"]["path"]) / "tokenizer.json"))
    queue, inputs = [], {}
    for row in data:
        if not row["correct"]:
            continue
        case = cases[row["id"]]
        prompt = tok.decode(row["tokens"], skip_special_tokens=False)
        raw = prompt.rsplit("</think>", 1)[-1]
        code = case["question"] + generation.CODE_END.split(raw, maxsplit=1)[0]
        digest = checker.digest_bytes(json.dumps([code, case["tests"]]).encode())
        queue.append({"id": case["id"], "checker_input_sha256": digest})
        inputs[case["id"]] = (case, prompt)
    frozen = {"protocol_sha256": sha(LOCK), "raw_packets": pins, "repeats": plan["repeats"],
              "programs": queue}
    if REPLAY_LOCK.exists():
        if source.READ(REPLAY_LOCK) != frozen:
            raise ValueError("The signature score replay inputs changed")
    else:
        write_json(REPLAY_LOCK, frozen)

    def audit(q):
        case, prompt = inputs[q["id"]]
        counts = dict(Counter(source.native.official.judge(GROUP, case, prompt)["verdict"]
                              for _ in range(plan["repeats"])))
        return q | {"verdicts": counts, "robust": counts.get("pass") == plan["repeats"]}

    with ThreadPoolExecutor(8) as pool:
        audited = list(pool.map(audit, queue))
    robust = {q["id"] for q in audited if q["robust"]}
    counts = {k: sum(q[k] for q in data) for k in ("correct", "conventional_body", "untouched_body")}
    counts |= {"robust_execution": len(robust), "eos": sum(x["finish"] == "eos" for x in data),
               "early_boundary": sum(x["finish"] == "stop" for x in data),
               "cap": sum(x["finish"] == "length" for x in data),
               "robust_end": sum(x["id"] in robust and x["finish"] == "eos" for x in data),
               "robust_end_body": sum(x["id"] in robust and x["finish"] == "eos" and
                                      x["untouched_body"] for x in data)}
    write_json(REPORT / "comparison.json", {"protocol_sha256": sha(LOCK), "repeat_sha256": sha(REPLAY_LOCK),
                  "counts": counts, "repeat_execution": audited,
                  "robust_cases": [{"id": x["id"], "finish": x["finish"], "tokens": len(x["tokens"]),
                                    "untouched_body": x["untouched_body"]} for x in data if x["id"] in robust]})
    print(counts, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("freeze", "run", "compare"))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    plan = freeze()
    if args.mode == "freeze":
        print(sha(LOCK), plan["shape"], flush=True)
    elif args.mode == "compare":
        compare(plan)
    else:
        gate = source.native.official.linear.WORK.parent / f"cuda{args.gpu}.lease"
        with gate.open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            run(plan, args.gpu)
