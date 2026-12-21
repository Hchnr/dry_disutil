"""Check native Code-only advantages on the independent role panel."""

import argparse
import fcntl
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import audit_olmo31_code_role_transfer as panel
from scripts.ifeval_run import sha, verify, write_json

old = panel.old
REPORT = panel.REPORT / "natural_sources"
LOCK = REPORT / "protocol.json"
DOSES = (1, 4, 8, 16)
SWAP = 16


def load_natural():
    records = {}
    for role in old.ROLES:
        receipt = old.READ(panel.REPORT / role / "natural.json")
        verify(panel.LOCK, receipt["protocol_sha256"])
        path = Path(receipt["raw"])
        verify(path, receipt["raw_sha256"])
        records[role] = old.READ(path)
    return records


def freeze():
    base = panel.freeze()
    if LOCK.exists():
        plan = old.READ(LOCK)
        for p, digest in plan["pins"].items():
            verify(Path(p), digest)
        return plan
    roles = load_natural()
    pins = (Path(__file__), panel.LOCK, panel.CASES, *(panel.REPORT / r / "natural.json" for r in old.ROLES))
    plan = base | {
        "pins": {str(p): sha(p) for p in pins}, "sizes": DOSES, "swap": SWAP,
        "selected": sorted(qid for qid, r in roles["code31"].items() if r["correct"] and not roles["anchor"][qid]["correct"]),
        "scope": "Retrospective diagnosis of all Code-only nature wins on the independent role panel. "
                 "Require both native continuations to reproduce exactly, and keep the forced window "
                 "under half the donor continuation with an incomplete program. Contrast the first fork "
                 "with a symmetric swap of exactly 16 early tokens. No fit or checkpoint selection.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, plan)
    return plan


def queues(plan, tok, histories):
    blocks = []
    q_set = {q["id"]: q for q in old.READ(panel.CASES)}
    for key in plan["selected"]:
        q = q_set[key]
        a, b = (histories[r][key]["tokens"] for r in old.ROLES)
        first = old.REPLAY.first_difference(a, b)
        if first is None:
            continue
        allowed = [n for n in plan["sizes"] if first + n <= len(b) // 2
                   and not old.OLD.judge(old.GROUP, q, tok.decode(b[:first + n], skip_special_tokens=False))["correct"]]
        swap = min(len(a), len(b)) >= 2 * plan["swap"] and a[:plan["swap"]] != b[:plan["swap"]] and not any(
            old.OLD.judge(old.GROUP, q, tok.decode(seq[:plan["swap"]], skip_special_tokens=False))["correct"]
            for seq in (a, b))
        blocks.append({"case": q, "common": b[:first], "pivot": first, "native_first": a[first],
                       "donor_suffix": b[first:], "foil_suffix": [], "sizes": allowed, "swap": swap})
    return blocks


@torch.inference_mode()
def run(plan, role, device):
    spec = plan["sources"][role]
    root = Path(spec["path"])
    for file, dig in spec["shards"].items():
        verify(root / file, dig)
    model = old.OLD.BASE.common.load_model(root, device)
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    histories = load_natural()
    trial = queues(plan, tok, histories)
    max_prompt = (max(len(q["input_ids"]) for q in old.READ(panel.CASES)) + 63) // 64 * 64
    cap = (max_prompt + plan["limits"][old.GROUP] + 127) // 128 * 128
    b = plan["batch"]
    output = {}
    with decoder_layer_rope():
        native = SpliceDecoder(model, batch=b, context=cap, max_prompt=max_prompt, physical_batch=b)
        natural = old.REPLAY.release(native, tok, trial, old.GROUP, plan)
        for q in trial:
            ident = q["case"]["id"]
            r, expected = natural[ident], histories[role][ident]
            if any(r[k] != expected[k] for k in ("tokens", "correct", "strict", "finish")):
                raise ValueError("Natural role outcome could not be replayed exactly")
            output[ident] = {"pivot": q["pivot"], "same_history": {}, "natural_pass": r["correct"],
                             "tokens": len(r["tokens"])}
        if role == "anchor":
            for n in DOSES:
                candidates = [q for q in trial if n in q["sizes"]]
                spliced = old.REPLAY.release(native, tok, candidates, old.GROUP, plan, n)
                for ident, r in spliced.items():
                    if len(r["applied"]) != n:
                        raise ValueError("A causal source splice did not reach its own pivot")
                    output[ident]["same_history"][str(n)] = bool(r["correct"])
        other = "code31" if role == "anchor" else "anchor"
        swaps = [{"case": q["case"], "seed": histories[other][q["case"]["id"]]["tokens"][:SWAP]}
                 for q in trial if q["swap"]]
        force = lambda row, dose, foil: old.ForcedSeed(tuple(row["seed"]))
        with patch.object(old.REPLAY, "make_splice", force):
            different = old.REPLAY.release(native, tok, swaps, old.GROUP, plan)
        for ident, r in different.items():
            if len(r["applied"]) != SWAP:
                raise ValueError("Unequal full-window intervention")
            output[ident]["other_history"] = r["correct"]
    write_json(REPORT / f"{role}.json", {"protocol_sha256": sha(LOCK), "checkpoint": spec, "cases": output})
    print(role, output, flush=True)


def summarize(plan):
    outcome = {}
    for role in old.ROLES:
        file = REPORT / f"{role}.json"
        artifact = old.READ(file)
        verify(LOCK, artifact["protocol_sha256"])
        if artifact["checkpoint"] != plan["sources"][role]:
            raise ValueError("Crossover used another checkpoint")
        outcome[role] = artifact["cases"]
    records = {}
    for k in outcome["anchor"]:
        a, b = (outcome[r][k] for r in old.ROLES)
        records[k] = {"pivot": a["pivot"], "same_history_code_action": a["same_history"],
                      "math_from_code_history": a.get("other_history"), "code_from_math_history": b.get("other_history")}
    write_json(REPORT / "result.json", {"protocol_sha256": sha(LOCK),
                                       "by_prompt": records, "original_wins": plan["selected"]})
    print(records, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("actions", nargs="+", choices=("freeze", "report", *old.ROLES))
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    p = freeze()
    for a in args.actions:
        if a == "freeze":
            print(sha(LOCK), flush=True)
        elif a == "report":
            summarize(p)
        else:
            with (old.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                device = torch.device(f"cuda:{args.gpu}")
                torch.cuda.set_device(device)
                torch.backends.cuda.matmul.allow_tf32 = False
                run(p, a, device)
