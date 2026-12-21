"""Change one sentence while holding the native code signature fixed."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_signature_ladder as ladder
from scripts.ifeval_run import sha, verify, write_json

REPORT = ladder.REPORT / "stub_clause"
WORK = ladder.WORK / "stub_clause"
LOCK = REPORT / "protocol.json"
ROWS = WORK / "rows.json"
READ = ladder.READ
STEMS = (
    "Write a complete implementation for the function described in the specification below.",
    "Please implement the function from the specification and examples shown below.",
    "Implement the function according to the required input and output described below.",
    "Write the implementation for the Python function as described in the text below.",
    "Write the implementation for the Python function described in the specification.",
    "Write the complete Python implementation for the function specified below.",
)
ROLES = ("fusion_parent", "math31")


def freeze():
    p = ladder.freeze()
    if LOCK.exists():
        q = READ(LOCK)
        for name, h in q["pins"].items():
            verify(Path(name), h)
        verify(ROWS, q["rows_sha256"])
        return p
    tok = Tokenizer.from_file(str(Path(p["fixed"]["fusion_parent"]["path"]) / "tokenizer.json"))
    cases = READ(ladder.CASES)[ladder.GROUPS[1]]
    original = cases[0]["case"]["prompt"].split("\n\n", 1)[0]
    if any(not q["case"]["prompt"].startswith(original + "\n\n") for q in cases):
        raise ValueError("Source prompts lack a common opening sentence")
    encode = lambda text: tok.encode(text, add_special_tokens=False).ids
    width = len(encode(original + "\n\n"))
    choice = next((stem for stem in STEMS if len(encode(stem + "\n\n")) == width
                   and all(encode(stem + q["case"]["prompt"][len(original):])[width:]
                           == q["case"]["input_ids"][width:] for q in cases)), None)
    if choice is None:
        raise ValueError("No neutral sentence preserved the registered suffix positions")
    revised = []
    for q in cases:
        prompt = choice + q["case"]["prompt"][len(original):]
        ids = encode(prompt)
        if len(ids) != len(q["case"]["input_ids"]):
            raise ValueError("Replacement changed physical length")
        revised.append(q | {"case": q["case"] | {"prompt": prompt, "input_ids": ids}})
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    ladder.PAIR.SAVE(ROWS, revised)
    write_json(LOCK, {"pins": {str(f): sha(f) for f in (Path(__file__), ladder.LOCK, ladder.CASES)},
                     "rows_sha256": sha(ROWS), "original_sentence": original, "neutral_sentence": choice,
                     "prefix_tokens": width, "scope": "Replace one sentence while preserving all subsequent "
                     "token identities and positions. Intervene at the same output declaration."})
    return p


@torch.inference_mode()
def run(p, role, device):
    result, raw_path = REPORT / f"{role}.json", WORK / f"{role}.json"
    if result.exists():
        record = READ(result)
        verify(LOCK, record["protocol_sha256"])
        verify(raw_path, record["raw_sha256"])
        return
    spec = p["fixed"][role]
    root = Path(spec["path"])
    for file, h in spec["shards"].items():
        verify(root / file, h)
    model = ladder.ORACLE.BASE.common.load_model(root, device)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    rows = READ(ROWS)
    shape = p["shape"]["new"][ladder.GROUPS[1]]
    cfg = {"batch": p["batch"], "stops": p["stops"], "limits": {"code_closed": shape["cap"]}}
    with decoder_layer_rope(), patch.object(ladder.PAIR.REPLAY, "make_splice",
            lambda row, *_: ladder.PAIR.ForcedSeed(tuple(row["seeds"]["signature"]))):
        dec = SpliceDecoder(model, batch=p["batch"], physical_batch=p["batch"], context=shape["context"],
                            max_prompt=shape["prompt_width"])
        raw = ladder.PAIR.REPLAY.release(dec, tok, rows, "code_closed", cfg)
    data = {}
    for q in rows:
        k, seed = q["case"]["id"], q["seeds"]["signature"]
        if raw[k]["applied"] != seed or raw[k]["tokens"][:len(seed)] != seed:
            raise ValueError("The canonical function declaration did not stay fixed")
        data[k] = ladder.outcome(tok, raw[k], q["name"])
    ladder.PAIR.SAVE(raw_path, raw)
    write_json(result, {"protocol_sha256": sha(LOCK), "raw_sha256": sha(raw_path), "raw": str(raw_path),
                        "outcomes": data})
    print(role, sum(q["correct"] for q in data.values()), len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *ROLES))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    p = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            dev = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(dev)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(p, args.role, dev)
