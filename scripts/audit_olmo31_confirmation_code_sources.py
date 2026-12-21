"""Test the complementary Code3.1 actions found in the completed confirmation."""

import argparse
import fcntl
from pathlib import Path

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from drydistill.olmo_prefix_splice import SpliceDecoder
from scripts import olmo31_causal_ffn_margin_floor as study
from scripts import olmo31_prefix_guard_confirmation as confirm
from scripts.ifeval_run import sha, verify, write_json

REPLAY = confirm.guard.REPLAY
READ = confirm.guard.READ
GROUP = "code_completion"
DEPTHS = (1, 4, 8, 16, 32)


@torch.inference_mode()
def run(device):
    plan = confirm.freeze()
    proof = confirm.REPORT / "evaluation.json"
    report = READ(proof)
    verify(confirm.LOCK, report["protocol_sha256"])
    histories = {}
    for name in confirm.ROLES:
        receipt = confirm.REPORT / f"{name}_{GROUP}.json"
        verify(receipt, report["evidence"][str(receipt)])
        info = READ(receipt)
        verify(Path(info["raw"]), info["raw_sha256"])
        histories[name] = READ(Path(info["raw"]))
    rows = READ(confirm.CASES)[GROUP]
    base = plan["sources"]["anchor"]
    path = Path(base["path"])
    for name, fingerprint in base["shards"].items():
        verify(path / name, fingerprint)
    net = confirm.OLD.BASE.common.load_model(path, device)
    tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    selected = []
    for q in rows:
        ident = q["id"]
        a, b = (histories[role][ident] for role in ("anchor", "code31"))
        if a["correct"] or not b["correct"]:
            continue
        first = REPLAY.first_difference(a["tokens"], b["tokens"])
        if first is None:
            continue
        common, tail = b["tokens"][:first], b["tokens"][first:]
        allowed = [n for n in DEPTHS if n < len(tail) and first + n <= len(b["tokens"]) // 2
                   and not confirm.OLD.judge(GROUP, q, tok.decode(common + tail[:n],
                                                                 skip_special_tokens=False))["correct"]]
        if allowed:
            selected.append({"case": q, "common": common, "native_first": a["tokens"][first], "pivot": first,
                             "donor_suffix": tail, "foil_suffix": [], "allowed": allowed})
    width = (max(len(q["input_ids"]) for q in rows) + 63) // 64 * 64
    cap = (width + plan["limits"][GROUP] + 127) // 128 * 128
    batch = plan["batch"]
    summary = {}
    with decoder_layer_rope():
        dec = SpliceDecoder(net, batch=batch, physical_batch=batch, context=cap, max_prompt=width)
        observed = REPLAY.release(dec, tok, selected, GROUP, plan)
        for row in selected:
            qid = row["case"]["id"]
            a = histories["anchor"][qid]
            if any(observed[qid][k] != a[k] for k in ("tokens", "finish", "correct", "strict")):
                raise ValueError("The registered recipient history failed exact replay")
            summary[qid] = {"pivot": row["pivot"], "free_result_by_original_role": {
                r: d[qid]["correct"] for r, d in histories.items()}, "doses": {}}
        for n in DEPTHS:
            eligible = [row for row in selected if n in row["allowed"]]
            for qid, result in REPLAY.release(dec, tok, eligible, GROUP, plan, n).items():
                if len(result["applied"]) != n:
                    raise ValueError("The prescribed source tokens were not released")
                summary[qid]["doses"][str(n)] = {"passed": result["correct"], "finish": result["finish"]}
    write_json(study.REPORT / "confirmation_code_sources.json", {"evaluation_sha256": sha(proof),
               "method_sha256": sha(Path(__file__)), "exact_recipient_replay": len(selected), "cases": summary,
               "scope": "Post-score causal diagnostics on the two novel Code3.1-only completion cases. No selection "
                        "or checkpoint edits were made for the completed confirmation based on these examples."})
    print(summary, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--gpu", type=int, default=0)
    args = cli.parse_args()
    with (confirm.OLD.linear.WORK.parent / f"cuda{args.gpu}.lease").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        run(device)
