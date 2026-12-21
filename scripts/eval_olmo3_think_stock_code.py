"""Stock repository function-continuation control on the same new program cases."""

import argparse
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import Decoder, decoder_layer_rope
from scripts import eval_olmo3_think_complementarity as base
from scripts.ifeval_run import sha, verify, write_json

LOCK = base.REPORT / "stock_code_protocol.json"
MAX_NEW = 768


def freeze(p):
    if LOCK.exists():
        result = base.read(LOCK)
        for path, digest in result["pins"].items():
            verify(Path(path), digest)
        return result
    inputs = [base.WORK / f"{role}_closed_code.json" for role in ("math31", "code31")]
    for path in inputs:
        verify(base.REPORT / "closed_code_protocol.json", base.read(path)["protocol_sha256"])
    aliases = set().union(*p["vocabulary_differences_from_math31"].values())
    tokenizers = {r: Tokenizer.from_file(str(d / "tokenizer.json")) for r, d in base.PATHS.items()}
    table = []
    for q in p["rows"]["code"]:
        prompt = "\n".join("# " + line for line in q["question"].splitlines()) + "\n\n" + q["heading"] + "\n"
        ids = tokenizers["math31"].encode(prompt, add_special_tokens=False).ids
        if aliases.intersection(ids) or any(t.encode(prompt, add_special_tokens=False).ids != ids for t in tokenizers.values()):
            raise ValueError(f"Stock prefix tokenization changed for {q['id']}")
        table.append(q | {"prompt": prompt, "input_ids": ids})
    paths = [Path(__file__), base.LOCK, base.REPORT / "closed_code_protocol.json", *inputs,
             Path("scripts/eval_olmo31_sparse_branch_repair.py")]
    result = {"pins": {str(f): sha(f) for f in paths}, "rows": table, "max_new": MAX_NEW,
              "scope": "Secondary same-item task-interface control, fixed after both full-code styles yielded zero strict positives for the two resident teachers. Switch to the repository's established native code completion prompt: Python question comments followed by the function signature, no natural-language directions to emit a full fenced function, append the first generated body before a legacy suffix. Same native model, cap and stops for all teachers. Preserve all previous scores; no candidate fitted.",
              "scorer": "scripts.eval_olmo31_transfer_budget.correct dispatches to the repository's original APPS completion scorer. Strict requires all assertions plus actual EOS."}
    write_json(LOCK, result)
    return result


@torch.inference_mode()
def run(p, q, role, device):
    path = base.PATHS[role]
    for name, digest in p["models"][role]["shards"].items():
        verify(path / name, digest)
    if role == "think" and base.read(path / "source.json") != base.read(Path(p["models"][role]["receipt"])):
        raise ValueError("Wrong pinned Think checkpoint")
    model = base.common.load_model(path, device)
    if sum(t.numel() for t in model.parameters()) != p["params"]:
        raise ValueError("Wrong complete teacher parameter count")
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    items = [(r, r["input_ids"], q["max_new"]) for r in q["rows"]]
    context = ((max(len(ids) + limit for _, ids, limit in items) + 127) // 128) * 128
    witness = base.common.WitnessTokenizer(tok)
    raw = []
    with decoder_layer_rope():
        decoder = Decoder(model, batch=p["batch"], context=context)
        for row, text, count, finish in decoder.generate(items, p["stops"], witness, lambda *_: False):
            tokens = list(witness.ids)
            if len(tokens) != count or tok.decode(tokens, skip_special_tokens=False) != text:
                raise ValueError("The native code body witness changed")
            ok, verdict = base.common.correct("code", row, text)
            raw.append({"id": row["id"], "tokens": tokens, "correct": ok, "verdict": verdict,
                        "finish": finish, "strict": ok and finish == "eos"})
    out = base.WORK / f"{role}_stock_code.json"
    write_json(out, {"protocol_sha256": sha(LOCK), "role": role, "rows": raw})
    print("stock program control", role, {k: sum(r[k] for r in raw) for k in ("strict", "correct")},
          "eos", sum(r["finish"] == "eos" for r in raw), len(raw), sha(out), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("freeze", *base.ROLES))
    parser.add_argument("--device", default="cuda:0")
    opts = parser.parse_args()
    plan = base.freeze()
    control = freeze(plan)
    print("frozen stock code prompt control", sha(LOCK), len(control["rows"]), flush=True)
    if opts.role != "freeze":
        run(plan, control, opts.role, opts.device)
