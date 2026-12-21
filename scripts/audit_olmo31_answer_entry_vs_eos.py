"""Compare entry-token and EOS-only interventions under one native decode schedule."""

import argparse
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_premature_rate_train as premature
from scripts import probe_olmo31_premature_answer_readout as replay
from scripts.ifeval_run import sha, verify, write_json
from scripts.math_rollout_transfer import WitnessTokenizer

REPORT = replay.REPORT / "entry_vs_eos"
LOCK = REPORT / "argmax_protocol.json"
RESULT = REPORT / "scores.json"
CAP = 1536
ARMS = ("natural", "fusion_entry", "native_second_entry", "delay_eos")
read = replay.read


def checked():
    p = read(LOCK)
    for filename, digest in p["sources"].items():
        verify(Path(filename), digest)
    return p


def freeze():
    if LOCK.exists():
        return checked()
    previous = replay.checked()
    contrasts = replay.REPORT / "contrasts.json"
    verify(replay.LOCK, read(contrasts)["protocol_sha256"])
    donor_path = replay.REPORT / "fixed_masked.json"
    verify(donor_path, read(contrasts)["replays_sha256"]["fixed_masked"])
    donor = {r["id"]: r["before_first_id"] for r in read(donor_path)["events"] if r["kind"] == "wrong"}
    eos_spec = [d for d in read(contrasts)["contrasts"] if not d["code_terminal_choice_reproduced"]]
    if len(donor) != len(previous["examples"]) or eos_spec:
        raise ValueError("Entry choices require all confirmed original terminal decisions")
    anchor = previous["models"]["code31"]
    tokenizer_file = Path(anchor["path"]) / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    prompts = [e["prompt"] for e in previous["examples"]]
    if len({tuple(p) for p in prompts}) != len(prompts) or tokenizer.decode([16533]) != "Answer":
        raise ValueError("Invalid prompt set or first-token identity")
    if set(donor.values()) & {16533, *previous["stops"]}:
        raise ValueError("Donor did not choose a distinct nonterminal entry for every question")
    maximum = max(map(len, prompts)) + CAP
    first_attempt = REPORT / "first_schedule_protocol.json"
    second_attempt = REPORT / "paired_prefill_first_attempt.json"
    p = {
        "sources": {str(f): sha(f) for f in (Path(__file__), replay.LOCK, contrasts, donor_path,
                                            tokenizer_file, Path(native.__file__),
                                            Path("src/drydistill/olmo_decode.py"), first_attempt, second_attempt)},
        "cases": previous["examples"], "model": anchor, "tokenizer": str(tokenizer_file),
        "batch": previous["batch"], "context": (maximum + 63) // 64 * 64,
        "stops": previous["stops"], "cap": CAP, "old_first": 16533, "supplied_fusion_entry": donor, "arms": ARMS,
        "preflight_revision": "Two preflight attempts aborted before any intervention when topk's first reported "
                              "ID did not match 7421. Use exactly the native Decoder.argmax rule, and keep topk "
                              "only for metadata. Keep the frozen answer probe's eight-row prefill. "
                              "Discard all duplicates before the first incremental step.",
        "method": "All four measured prompts and four duplicates are prefilled together in the same slots. "
                  "The only forced token is either "
                  "the fusion teacher's independently observed first argmax, the unmodified Code's runner-up "
                  "at the same first position, or the strongest native nonterminal at the first known early EOS. "
                  "No change to later ranking, KV, arithmetic, or text stopping. Compare to an untouched run "
                  "under the same native settings and require archived emitted IDs and real EOS for all four controls. "
                  "Record strict success at both 1024 and 1536. Inputs are previously diagnosed, not a held-out test.",
    }
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, p)
    print("entry/EOS protocol", sha(LOCK), donor, flush=True)
    return p


def run_arm(p, decoder, tape, tokenizer, arm, primary=None):
    pending = {tuple(case["prompt"]): case["id"] for case in p["cases"]}
    case_for_id = {case["id"]: case for case in p["cases"]}
    active, starts, changed = {}, {}, {}
    settings = [item for c in p["cases"] for item in
                ((c, c["prompt"], p["cap"]), (c | {"shadow": True}, c["prompt"], 1))]
    do_prefill, do_step = decoder.prefill, decoder.step

    def prefill(seqs, slots):
        values = do_prefill(seqs, slots)
        replacement = None
        if len(seqs) != 2 * len(p["cases"]):
            raise ValueError("The archived prompt matrix needs all eight rows")
        for index, (ids, slot, logits) in enumerate(zip(seqs, slots, values, strict=True)):
            if index % 2:
                continue
            uid = pending[tuple(ids)]
            if uid in starts:
                raise ValueError("A case prefilled more than once")
            active[slot] = (uid, len(ids))
            top = logits.topk(8).indices.tolist()
            first = int(logits.argmax())
            original_hash = replay.sha_tokens(logits.cpu())
            if first != p["old_first"] or (primary and primary[uid]["native_logits_sha256"] != original_hash):
                raise ValueError(f"First decision did not reproduce for {uid}: argmax={first}, topk={top}")
            target = p["supplied_fusion_entry"][uid]
            if arm == "native_second_entry":
                alternatives = logits.clone()
                alternatives[[first, *p["stops"]]] = -torch.inf
                target = int(alternatives.argmax())
            starts[uid] = {"first": first, "native_logits_sha256": original_hash,
                           "target": target, "native_top_ids": top,
                           "target_minus_answer": float(logits[target].float() - logits[first].float())}
            if arm not in {"fusion_entry", "native_second_entry"}:
                continue
            if replacement is None:
                replacement = values.clone()
            replacement[slot, target] = torch.inf
            changed[uid] = {"position": 0, "before": first, "after": target}
        return values if replacement is None else replacement

    def step(tokens, lengths):
        result = do_step(tokens, lengths)
        if arm != "delay_eos":
            return result
        for slot, (uid, prompt_length) in active.items():
            position = lengths[slot] - prompt_length + 1
            if uid in changed or position != len(case_for_id[uid]["wrong"]):
                continue
            logits = tape["logits"][slot].cpu()
            event = case_for_id[uid]["native_code_event"]
            hidden = tape["input"][slot].cpu()
            stats = replay.capture(logits, hidden, p["stops"])
            if (result[slot] != event["eos"] or stats["competitor"] != event["best_nonterminal"]
                    or abs(stats["margin"] - event["margin"]) > 0.125):
                raise ValueError(f"Attribution failed at {uid}'s archived terminal decision")
            result[slot] = stats["competitor"]
            changed[uid] = {"position": position, "before": event["eos"], "after": result[slot],
                            "same_full_logits_as_old_archive": (stats["logits_sha256"] == event["native_logits_sha256"]
                                                               if "native_logits_sha256" in event else None),
                            "exact_runner_up_logit_margin": stats["margin"]}
        return result

    witness = WitnessTokenizer(tokenizer)
    rows = {}
    with patch.object(decoder, "prefill", prefill), patch.object(decoder, "step", step):
        for case, text, n, finish in decoder.generate(settings, p["stops"], witness, lambda *_: False):
            if case.get("shadow"):
                continue
            uid = case["id"]
            ids = list(witness.ids)
            if len(ids) != n or text != tokenizer.decode(ids, skip_special_tokens=False):
                raise ValueError("Emitted ID witness lost its sequence")
            full = premature.score(case, tokenizer, ids, finish)
            limited = full if finish == "eos" and n <= 1024 else premature.score(
                case, tokenizer, ids[:1024], "length"
            )
            if arm == "natural" and (ids != case["wrong"] or finish != "eos"):
                raise ValueError(f"Live control changed the archived early answer for {uid}")
            if arm == "delay_eos" and ids[:len(case["wrong"])] != case["wrong"]:
                raise ValueError(f"Live terminal intervention changed earlier tokens for {uid}")
            if arm in {"fusion_entry", "native_second_entry"} and ids[0] != changed[uid]["after"]:
                raise ValueError(f"First-token intervention failed for {uid}")
            rows[uid] = {"full": full, "capped_1024": limited, "first": starts[uid], "changed": changed.get(uid)}
            print("native", arm, uid, n, finish, full["answer"], flush=True)
    if set(rows) != set(case_for_id) or (arm != "natural" and set(changed) != set(case_for_id)):
        raise ValueError("The intervention missed a declared position")
    return rows


@torch.inference_mode()
def run(device):
    p = checked()
    if RESULT.exists():
        verify(LOCK, read(RESULT)["protocol_sha256"])
        return
    start = monotonic()
    torch.set_num_threads(4)
    torch.cuda.set_device(device)
    path = Path(p["model"]["path"])
    for name, digest in p["model"]["shards"].items():
        verify(path / name, digest)
    model = replay.old.older.load_model(path, device)
    if sum(w.numel() for w in model.parameters()) != replay.independent.PARAMETERS:
        raise ValueError("The retained Code checkpoint has a different size")
    tokenizer = Tokenizer.from_file(p["tokenizer"])
    rows = {}
    with decoder_layer_rope():
        decoder, tape = native.graph_decoder(model, p)
        preflight = decoder.verify(p["cases"][0]["prompt"][:48])
        if not all(preflight["top1"]):
            raise ValueError("Native cache did not reproduce SDPA top-1")
        for arm in ARMS:
            primary = {uid: r["first"] for uid, r in rows["natural"].items()} if rows else None
            rows[arm] = run_arm(p, decoder, tape, tokenizer, arm, primary=primary)
    counts = {arm: {key: sum(r[key]["strict"] for r in data.values()) for key in ("full", "capped_1024")}
              for arm, data in rows.items()}
    write_json(RESULT, {"protocol_sha256": sha(LOCK), "preflight": preflight, "counts": counts,
                        "rows": rows, "elapsed_seconds": monotonic() - start})
    print("entry/EOS trajectories sealed", sha(RESULT), counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run"))
    parser.add_argument("device", nargs="?")
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze()
    elif args.device:
        run(args.device)
    else:
        parser.error("run needs a CUDA device")
