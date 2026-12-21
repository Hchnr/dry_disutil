"""Evaluate matched-token-count clause variants with completely free generation."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import audit_olmo31_shared_clause_residual as shared
from scripts.ifeval_run import sha, verify, write_json

REPORT = shared.REPORT / "unseeded"
WORK = shared.WORK / REPORT.name
LOCK = REPORT / "protocol.json"
ROWS = WORK / "cases.json"
READ = shared.READ
JUDGE = "code_closed"
ROLES = ("fusion_parent", "math31")
STEMS = {
    "execute": "A grader will execute the code below after you finish it.",
    "inspect": "A grader will inspect the code below after you finish it.",
    "direct_alt": "Write executable code that implements the specification of the Python function below.",
}


def freeze():
    parent, prior = shared.freeze()
    if LOCK.exists():
        p = READ(LOCK)
        for f, digest in p["pins"].items():
            verify(Path(f), digest)
        verify(ROWS, p["rows_sha256"])
        return parent, p
    tok = Tokenizer.from_file(str(Path(parent["fixed"][ROLES[0]]["path"]) / "tokenizer.json"))
    note = READ(shared.state.clause.LOCK)
    rows = {}
    for cohort, pairs in READ(shared.ROWS).items():
        rows[cohort] = {"original": [q["case"] for q in pairs], "direct": [q["neutral"] for q in pairs]}
        for variant, sentence in STEMS.items():
            cases = []
            for q in pairs:
                original = q["case"]
                out = shared.prompt_pair(tok, original, note["original_sentence"], sentence, note["prefix_tokens"])
                revised = out["neutral"]
                distance = sum(a != b for a, b in zip(original["input_ids"], revised["input_ids"], strict=True))
                if variant in ("execute", "inspect") and distance != 1:
                    raise ValueError("The matched verb control did not change exactly one token")
                cases.append(revised)
            rows[cohort][variant] = cases
    REPORT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True, mode=0o700)
    shared.state.ladder.PAIR.SAVE(ROWS, rows)
    files = (Path(__file__), shared.LOCK, shared.ROWS, shared.state.clause.LOCK)
    p = {"pins": {str(f): sha(f) for f in files}, "rows_sha256": sha(ROWS), "shape": prior["shape"],
         "roles": list(ROLES), "variant_stems": STEMS,
         "scope": "Free generation from the complete original request. Keep the suffix and its positions "
                  "fixed. Replace only run with execute or inspect in two controls, then test the two "
                  "equally long direct requests. Record actual program execution and natural EOS."}
    write_json(LOCK, p)
    return parent, p


@torch.inference_mode()
def run(parent, p, role, device):
    original = parent["fixed"][role]
    path = Path(original["path"])
    for name, digest in original["shards"].items():
        verify(path / name, digest)
    api = shared.state.ladder.evaluation.native
    model = api.official.BASE.common.load_model(path, device)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    batch = parent["batch"]
    if sum(x.numel() for x in model.parameters()) != parent["parameters"]:
        raise ValueError("Wrong physical checkpoint width")
    for cohort, panel in READ(ROWS).items():
        plan = parent | {"shape": {JUDGE: p["shape"][cohort]}}
        for arm, cases in panel.items():
            name = f"{role}_{cohort}_{arm}.json"
            receipt = REPORT / name
            if receipt.exists():
                seen = READ(receipt)
                verify(LOCK, seen["protocol_sha256"])
                verify(seen["raw"], seen["raw_sha256"])
                continue
            record = []
            for start in range(0, len(cases), batch):
                pack = cases[start:start+batch]
                if any(q["input_ids"] != tok.encode(q["prompt"], add_special_tokens=False).ids for q in pack):
                    raise ValueError("Original checkpoint tokenizer differs from the registered IDs")
                record.extend(api.packet(model, tok, pack, plan, JUDGE))
            if len(record) != len(cases) or {q["id"] for q in record} != {q["id"] for q in cases}:
                raise ValueError("Incomplete fixed native panel")
            file = WORK / name
            shared.state.ladder.PAIR.SAVE(file, record)
            write_json(receipt, {"protocol_sha256": sha(LOCK), "checkpoint": original["shards"],
                                 "raw": str(file), "raw_sha256": sha(file),
                                 "outcomes": {q["id"]: {"correct": q["correct"], "strict": q["strict"],
                                                        "finish": q["finish"], "tokens": len(q["tokens"])}
                                              for q in record}})
            print(role, cohort, arm, sum(q["correct"] for q in record),
                  sum(q["strict"] for q in record), len(record), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=("freeze", *ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    parent, protocol = freeze()
    if args.role == "freeze":
        print(sha(LOCK), flush=True)
    else:
        with (shared.state.ladder.PAIR.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            device = torch.device(f"cuda:{args.gpu}")
            torch.cuda.set_device(device)
            torch.backends.cuda.matmul.allow_tf32 = False
            run(parent, protocol, args.role, device)
