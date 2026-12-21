"""Locate a transferable program step after a verified Python function signature."""

import argparse
import ast
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import eval_olmo31_paired_format_readout as evaluation
from scripts.ifeval_run import sha, verify, write_json

REPORT = evaluation.REPORT / "signature_ladder"
WORK = evaluation.WORK / "signature_ladder"
LOCK = REPORT / "protocol.json"
CASES = WORK / "cases.json"
GROUPS = ("code_full_a", "code_full_b")
FRAMES = ("delimiter", "signature", "documented")
ROLES = ("math31", "code31", "fusion_parent")
READ = evaluation.READ
PAIR = evaluation.fit.CORE.old
ORACLE = evaluation.native.official


def stub_for(row):
    source = row["question"]
    defs = ast.parse(source).body
    if len(defs) != 1 or not isinstance(defs[0], ast.FunctionDef) or defs[0].lineno != 1:
        raise ValueError("Expected the single authored function with a known declaration")
    header = source.splitlines()[0]
    parsed = ast.parse(header + "\n    pass\n").body[0]
    if parsed.name != defs[0].name or ast.dump(parsed.args) != ast.dump(defs[0].args):
        raise ValueError("The shorter scaffold changed the required signature")
    return header + "\n", defs[0].name


def freeze():
    p = evaluation.freeze()
    earlier = evaluation.REPORT / "new_summary.json"
    verify(evaluation.LOCK, READ(earlier)["protocol_sha256"])
    pins = (Path(__file__), evaluation.LOCK, evaluation.fresh.LOCK, evaluation.fresh.ROWS, earlier)
    if LOCK.exists():
        saved = READ(LOCK)
        for path, h in saved["pins"].items():
            verify(Path(path), h)
        verify(CASES, saved["case_sha256"])
        return p
    tokenizer = Tokenizer.from_file(str(Path(p["fixed"]["math31"]["path"]) / "tokenizer.json"))
    rows = {}
    opening = "```python\n"
    for group in GROUPS:
        rows[group] = []
        for case in evaluation.prompts("new")[group]:
            signature, name = stub_for(case)
            seeds = {
                "delimiter": opening,
                "signature": opening + signature,
                "documented": opening + case["question"],
            }
            encoded = {}
            for arm, value in seeds.items():
                ids = tokenizer.encode(value, add_special_tokens=False).ids
                if tokenizer.decode(ids, skip_special_tokens=False) != value or any(t in p["stops"] for t in ids):
                    raise ValueError("Scaffold did not survive exact native tokenization")
                if ORACLE.judge("code_closed", case, value + "\n```")["correct"]:
                    raise ValueError("Output seed already passes the task")
                encoded[arm] = ids
            rows[group].append({"case": case, "name": name, "seeds": encoded})
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    PAIR.SAVE(CASES, rows)
    write_json(LOCK, {"pins": {str(path): sha(path) for path in pins}, "case_sha256": sha(CASES),
               "scope": "Diagnostic follow-up on the earlier evaluated functions. Equal prompts and "
                        "budgets. Force a delimiter, the supplied declaration, or its existing docstring; "
                        "none introduces any executable program statements."})
    return p


def decode_source(tok, ids):
    text = tok.decode(ids, skip_special_tokens=False).rsplit("</think>", 1)[-1]
    blocks = ORACLE.BASE.FENCED.findall(text)
    return (blocks[-1] if blocks else text).strip()


def outcome(tok, result, name):
    source = decode_source(tok, result["tokens"])
    parsed = True
    try:
        found = [q for q in ast.parse(source).body if isinstance(q, ast.FunctionDef)]
    except SyntaxError:
        found = []
        parsed = False
    return {"correct": result["correct"], "strict": result["strict"], "finish": result["finish"],
            "verdict": result["verdict"], "parsed": parsed, "declares_expected": any(f.name == name for f in found),
            "length": len(result["tokens"])}


@torch.inference_mode()
def generate(p, role, device):
    spec = p["fixed"][role]
    root = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(root / name, digest)
    model = ORACLE.BASE.common.load_model(root, device)
    if sum(q.numel() for q in model.parameters()) != p["parameters"]:
        raise ValueError("Parameter count changed")
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = READ(CASES)
    for group in GROUPS:
        shape = p["shape"]["new"][group]
        batch = p["batch"]
        cfg = {"batch": batch, "stops": p["stops"], "limits": {"code_closed": shape["cap"]}}
        with decoder_layer_rope():
            native = SpliceDecoder(model, batch=batch, physical_batch=batch, context=shape["context"],
                                    max_prompt=shape["prompt_width"])
            for kind in FRAMES:
                name = f"{role}_{group}_{kind}.json"
                receipt, raw_path = REPORT / name, WORK / name
                if receipt.exists():
                    seen = READ(receipt)
                    verify(LOCK, seen["protocol_sha256"])
                    verify(raw_path, seen["raw_sha256"])
                    continue
                select = lambda row, *_, variant=kind: PAIR.ForcedSeed(tuple(row["seeds"][variant]))
                with patch.object(PAIR.REPLAY, "make_splice", select):
                    raw = PAIR.REPLAY.release(native, tok, rows[group], "code_closed", cfg)
                reports = {}
                for q in rows[group]:
                    key = q["case"]["id"]
                    token_ids = q["seeds"][kind]
                    r = raw[key]
                    if r["applied"] != token_ids or r["tokens"][:len(token_ids)] != token_ids:
                        raise ValueError("Recorded trajectory does not match the requested scaffold")
                    reports[key] = outcome(tok, r, q["name"])
                PAIR.SAVE(raw_path, raw)
                write_json(receipt, {"protocol_sha256": sha(LOCK), "raw": str(raw_path), "raw_sha256": sha(raw_path),
                                     "outcomes": reports})
                print(role, group, kind, sum(t["correct"] for t in reports.values()),
                      sum(t["declares_expected"] for t in reports.values()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *ROLES))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    p = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            dev = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(dev)
            torch.backends.cuda.matmul.allow_tf32 = False
            generate(p, args.role, dev)
