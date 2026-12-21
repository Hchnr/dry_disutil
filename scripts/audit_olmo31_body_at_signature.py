"""Test verified teacher body prefixes with an identical function signature."""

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

REPORT = ladder.REPORT / "body_dose"
WORK = ladder.WORK / "body_dose"
LOCK = REPORT / "protocol.json"
ROWS = WORK / "rows.json"
READ = ladder.READ
DOSES = (4, 8, 16)
RECIPIENTS = ("math31", "fusion_parent")


def outcomes(role, group):
    path = ladder.REPORT / f"{role}_{group}_signature.json"
    q = READ(path)
    verify(ladder.LOCK, q["protocol_sha256"])
    raw = Path(q["raw"])
    verify(raw, q["raw_sha256"])
    return path, raw, READ(raw)


def freeze():
    p = ladder.freeze()
    if LOCK.exists():
        q = READ(LOCK)
        for name, digest in q["pins"].items():
            verify(Path(name), digest)
        verify(ROWS, q["rows_sha256"])
        return p
    tok = Tokenizer.from_file(str(Path(p["fixed"]["code31"]["path"]) / "tokenizer.json"))
    a, b = ladder.GROUPS
    by_id = {q["case"]["id"]: q for q in READ(ladder.CASES)[a]}
    regs = [Path(__file__), ladder.LOCK, ladder.CASES]
    receipt, raw, donors = outcomes("code31", a)
    regs.extend((receipt, raw))
    registered = {}
    for recipient in RECIPIENTS:
        receipt, raw, parents = outcomes(recipient, b)
        regs.extend((receipt, raw))
        registered[recipient] = []
        for row in READ(ladder.CASES)[b]:
            case = row["case"]
            key = case["id"]
            sig = row["seeds"]["signature"]
            if by_id[key]["seeds"]["signature"] != sig:
                raise ValueError("Body comparison requires identical declaration tokens")
            target, parent = donors[key], parents[key]
            if target["tokens"][:len(sig)] != sig or parent["tokens"][:len(sig)] != sig:
                raise ValueError("The original signature continuation used incompatible tokens")
            tests = {}
            for dose in DOSES:
                proposed = target["tokens"][:len(sig)+dose]
                self_seed = parent["tokens"][:len(sig)+dose]
                # These targets are selected from source development only.
                if not target["correct"] or parent["correct"] or len(target["tokens"])-len(sig) < 2*dose:
                    continue
                if len(self_seed) != len(proposed) or self_seed == proposed:
                    continue
                suffix = tok.decode(proposed[len(sig):], skip_special_tokens=False)
                if "```" in suffix or any(token in p["stops"] for token in proposed[len(sig):]):
                    continue
                if ladder.ORACLE.judge("code_closed", case,
                                       tok.decode(proposed, skip_special_tokens=False)+"\n```")["correct"]:
                    continue
                tests[str(dose)] = {"teacher": proposed, "self": self_seed}
            registered[recipient].append(row | {"eligible": tests, "teacher_passed": target["correct"],
                                                "self_passed": parent["correct"]})
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    ladder.PAIR.SAVE(ROWS, registered)
    write_json(LOCK, {"pins": {str(q): sha(q) for q in regs}, "rows_sha256": sha(ROWS), "doses": list(DOSES),
               "scope": "Source development follow-up only. Keep the required signature identical across prompts. "
                        "When Code3.1 succeeds under the first request and the recipient fails on the second, "
                        "force an incomplete suffix of the actual Code3.1 body. Compare that same number of "
                        "tokens from the recipient's own trajectory. Require the same model to generate the rest "
                        "normally. Seeds which already pass are excluded."})
    return p


@torch.inference_mode()
def run(p, role, device):
    spec = p["fixed"][role]
    root = Path(spec["path"])
    for name, h in spec["shards"].items():
        verify(root / name, h)
    model = ladder.ORACLE.BASE.common.load_model(root, device)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    group = ladder.GROUPS[1]
    shape = p["shape"]["new"][group]
    rows = READ(ROWS)[role]
    cfg = {"batch": p["batch"], "stops": p["stops"], "limits": {"code_closed": shape["cap"]}}
    with decoder_layer_rope():
        native = SpliceDecoder(model, batch=p["batch"], physical_batch=p["batch"], context=shape["context"],
                                max_prompt=shape["prompt_width"])
        for dose in DOSES:
            for arm in ("teacher", "self"):
                rows_for = [q for q in rows if str(dose) in q["eligible"]]
                name = f"{role}_{dose}_{arm}.json"
                path, raw_path = REPORT / name, WORK / name
                if path.exists():
                    existing = READ(path)
                    verify(LOCK, existing["protocol_sha256"])
                    verify(raw_path, existing["raw_sha256"])
                    continue
                for row in rows:
                    row["applied_seed"] = row["eligible"].get(str(dose), {}).get(arm, row["seeds"]["signature"])
                choose = lambda row, *_: ladder.PAIR.ForcedSeed(tuple(row["applied_seed"]))
                with patch.object(ladder.PAIR.REPLAY, "make_splice", choose):
                    raw = ladder.PAIR.REPLAY.release(native, tok, rows, "code_closed", cfg)
                for q in rows:
                    r = raw[q["case"]["id"]]
                    seed = q["applied_seed"]
                    if r["applied"] != seed or r["tokens"][:len(seed)] != seed:
                        raise ValueError("Actual causal intervention diverged before release")
                result = {q["case"]["id"]: ladder.outcome(tok, raw[q["case"]["id"]], q["name"]) for q in rows_for}
                ladder.PAIR.SAVE(raw_path, raw)
                write_json(path, {"protocol_sha256": sha(LOCK), "raw": str(raw_path),
                                  "raw_sha256": sha(raw_path), "outcomes": result})
                print(role, dose, arm, sum(q["correct"] for q in result.values()), len(result), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("role", choices=("freeze", *RECIPIENTS))
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    p = freeze()
    if a.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (ladder.PAIR.OLD.linear.WORK.parent / f"cuda{a.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            d = torch.device(f"cuda:{a.gpu}")
            torch.cuda.set_device(d)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(p, a.role, d)
