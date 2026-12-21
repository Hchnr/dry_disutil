"""Diagnose the open function-header completion behavior on the fixed teacher cases."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import eval_olmo3_think_complementarity as base
from scripts.ifeval_run import sha, verify, write_json

LOCK = base.REPORT / "closed_code_protocol.json"
CAP = 1536
SHORT = 768


def freeze(p):
    if LOCK.exists():
        q = base.read(LOCK)
        for name, digest in q["pins"].items():
            verify(Path(name), digest)
        return q
    original = [base.WORK / f"{r}_shared_code.json" for r in ("math31", "code31")]
    for path in original:
        result = base.read(path)
        verify(base.LOCK, result["protocol_sha256"])
        if any(x["finish"] != "length" for x in result["rows"]):
            raise ValueError("This secondary control was motivated by a pair of completely length-capped baselines")
    tokenizer = {r: Tokenizer.from_file(str(m / "tokenizer.json")) for r, m in base.PATHS.items()}
    aliases = set().union(*p["vocabulary_differences_from_math31"].values())
    rows = []
    for row in p["rows"]["code"]:
        prompt = ("Implement the Python function below. Respond with exactly one fenced Python code block containing "
                  "the complete function and no discussion.\n\n" + row["question"] + "\n\nRequired function signature: `"
                  + row["heading"] + "`\n\nWrite the complete implementation now.\n")
        ids = tokenizer["math31"].encode(prompt, add_special_tokens=False).ids
        if aliases.intersection(ids) or any(t.encode(prompt, add_special_tokens=False).ids != ids for t in tokenizer.values()):
            raise ValueError(f"Closed code prompt tokenization changed for {row['id']}")
        rows.append(row | {"prompt": prompt, "input_ids": ids})
    q = {"pins": {str(f): sha(f) for f in (Path(__file__), base.LOCK, *original)},
         "rows": rows, "cap": CAP, "clipped_cap": SHORT,
         "scope": "Secondary same-item diagnostic registered after the two existing specialist generations both ran to 768. Use an explicitly closed request: the function signature occurs inside inline quotes before a final user instruction, so the model is not completing an open Python definition. Compare all complete teachers under the same new prompt and context. Original archived results remain unchanged. No independent task assertion is added and no entity is selected. Strict at 1536 and metrics on clipped prefixes at 768 are reported separately; clipping is not a new decode with a separate context."}
    write_json(LOCK, q)
    return q


@torch.inference_mode()
def run(p, q, role, device):
    path = base.PATHS[role]
    for name, digest in p["models"][role]["shards"].items():
        verify(path / name, digest)
    if role == "think" and base.read(path / "source.json") != base.read(Path(p["models"][role]["receipt"])):
        raise ValueError("Wrong pinned Think checkpoint")
    model = base.common.load_model(path, device)
    if sum(t.numel() for t in model.parameters()) != p["params"]:
        raise ValueError("Wrong complete teacher geometry")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    setup = p | {"rows": {"code": q["rows"]}, "caps": {"code": q["cap"]}}
    raw = base.generate(model, tok, setup, role, "code", "shared")
    rows = {r["id"]: r for r in q["rows"]}
    for r in raw:
        count = len(r["tokens"])
        clip = r["tokens"][:q["clipped_cap"]]
        passed, reason = base.program_score(rows[r["id"]], tok.decode(clip, skip_special_tokens=False))
        r["clipped_correct"] = passed
        r["clipped_score"] = reason
        r["clipped_strict"] = passed and r["finish"] == "eos" and count < q["clipped_cap"]
    out = base.WORK / f"{role}_closed_code.json"
    write_json(out, {"protocol_sha256": sha(LOCK), "role": role, "rows": raw})
    print("closed program control", role, {k: sum(r[k] for r in raw) for k in
          ("strict", "correct", "clipped_strict", "clipped_correct")}, len(raw), sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *base.ROLES))
    parser.add_argument("--device", default="cuda:0")
    opts = parser.parse_args()
    p = base.freeze()
    q = freeze(p)
    print("frozen secondary code-template control", sha(LOCK), len(q["rows"]), flush=True)
    if opts.role != "freeze":
        run(p, q, opts.role, opts.device)
