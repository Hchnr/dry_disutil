"""Resolve the forced-prefill control by intervening inside the original live queue."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from tokenizers import Tokenizer

from drydistill.olmo_decode import decoder_layer_rope
from scripts import audit_olmo31_fusion_branch_transport_native_state as native
from scripts import audit_olmo31_standardized_math_prefix_dose as previous
from scripts.compression_nll import load_checkpoint
from scripts.ifeval_run import sha, verify, write_json

REPORT = previous.REPORT / "native_queue"
LOCK = REPORT / "protocol.json"
ROLES = ("own", "donor")


def freeze():
    p, _ = previous.freeze()
    if LOCK.exists():
        lock = previous.teachers.read(LOCK)
        for name, digest in lock["sources"].items():
            verify(Path(name), digest)
        return p, lock
    out = previous.teachers.read(previous.OUT)
    verify(previous.LOCK, out["protocol_sha256"])
    selection_path = previous.REPORT / "selected.json"
    verify(selection_path, out["selection_sha256"])
    # This is a diagnostic follow-up, selected for a positive donor result and a failed own replay.
    diagnostics = {row["id"]: row for row in out["rows"]
                   if row["force_donor_tokens_after_fork"] == 1 and row["donor"]["strict"]
                   and not row["exact_own_replay"]}
    tasks = [x for x in previous.teachers.read(selection_path)["arms"] if x["id"] in diagnostics]
    if len(tasks) != 1:
        raise ValueError("Expected the single unresolved one-token result on the fixed fusion")
    sources = (Path(__file__), previous.LOCK, previous.OUT, selection_path, previous.merged.LOCK,
               Path(native.__file__), Path("src/drydistill/olmo_decode.py"))
    lock = {"sources": {str(path): sha(path) for path in sources}, "case": tasks[0],
            "design": "Use the original native queue, exact prompts, model and batch. Both trials retain the "
                      "original live prefill, step and graph logits through the designated decision. In one trial "
                      "change the emitted argmax only at that decision. Count causal support only if the unchanged "
                      "trial exactly reproduces all original tokens and finish for the target, and the one-token "
                      "donor trial subsequently reaches an explicit correct number with native EOS."}
    REPORT.mkdir(parents=True, exist_ok=True)
    write_json(LOCK, lock)
    return p, lock


@torch.inference_mode()
def run(role, device):
    p, lock = freeze()
    out = REPORT / f"{role}.json"
    if out.exists():
        verify(LOCK, previous.teachers.read(out)["protocol_sha256"])
        return
    case = lock["case"]["case"]
    key, first, length = case["id"], lock["case"]["first"], len(case["input_ids"])
    if first <= 0:
        raise ValueError("Expected an incremental native graph decision")
    anchor, anchor_hash = previous.raw_rows(p, "fixed_masked")
    prompt_keys = {tuple(c["input_ids"]): c["id"] for c in p["cases"]}
    expected, alternative = (lock["case"][role][-1] for role in ROLES)
    spec = p["models"]["fixed_masked"]
    model_dir = Path(spec["path"])
    for name, digest in spec["shards"].items():
        verify(model_dir / name, digest)
    torch.cuda.set_device(device)
    torch.set_num_threads(4)
    model = load_checkpoint(model_dir, device)
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    active, physical = {}, {}
    completed_before, traces = [], []
    witness = previous.teachers.WitnessTokenizer(tok)
    with decoder_layer_rope():
        decoder, graph = native.graph_decoder(model, p)
        ordinary_prefill, ordinary_step = decoder.prefill, decoder.step

        def prefill(seq, slots):
            active.update((slot, prompt_keys[tuple(ids)]) for slot, ids in zip(slots, seq, strict=True))
            return ordinary_prefill(seq, slots)

        def step(tokens, lengths):
            out_ids = ordinary_step(tokens, lengths)
            if physical:
                return out_ids
            slot = next((s for s, current in active.items() if current == key), None)
            if slot is None or lengths[slot] != length + first - 1:
                return out_ids
            logits = graph["logits"][slot]
            if int(logits.argmax()) != out_ids[slot] or out_ids[slot] != expected:
                raise ValueError("The native run diverged before the selected control point")
            physical.update(slot=slot, original_token=expected, donor_token=alternative, cache_length=lengths[slot],
                            original_logit=float(logits[expected]), donor_logit=float(logits[alternative]),
                            previous_input_token=tokens[slot])
            if role == "donor":
                out_ids[slot] = alternative
            return out_ids

        queue = [(c, c["input_ids"], p["cap"]) for c in p["cases"]]
        with patch.object(decoder, "prefill", prefill), patch.object(decoder, "step", step):
            for c, _, count, finish in decoder.generate(queue, p["stops"], witness, lambda *_: False):
                ids = list(witness.ids)
                other = anchor[c["id"]]
                same = ids == other["tokens"] and finish == other["finish"]
                if len(ids) != count:
                    raise ValueError("Native token witness lost a token")
                if c["id"] == key:
                    row = previous.teachers.mark(c, tok, ids, finish)
                    traces.append(row)
                    if not physical or ids[:first] != other["tokens"][:first] or (
                        ids[first] != (expected if role == "own" else alternative)
                    ):
                        raise ValueError("The required shared prefix and one-token exception did not occur")
                    break
                completed_before.append({"id": c["id"], "identical_to_anchor": same})
    if len(traces) != 1:
        raise ValueError("Target failed to complete in the original queue")
    write_json(out, {"protocol_sha256": sha(LOCK), "anchor_sha256": anchor_hash, "arm": role,
                     "case": key, "native_fork": physical, "target": traces[0],
                     "completed_before_target": completed_before})
    print(role, key, traces[0]["answer"], traces[0]["finish"], len(traces[0]["tokens"]), flush=True)


def score():
    p, lock = freeze()
    rows = {role: previous.teachers.read(REPORT / f"{role}.json") for role in ROLES}
    original, anchor_hash = previous.raw_rows(p, "fixed_masked")
    case = lock["case"]["case"]["id"]
    for role, record in rows.items():
        verify(LOCK, record["protocol_sha256"])
        if record["arm"] != role or record["case"] != case or record["anchor_sha256"] != anchor_hash:
            raise ValueError("The original forced-token controls disagree with the protocol")
    own, donor = (rows[role]["target"] for role in ROLES)
    exact = (own["tokens"], own["finish"]) == (original[case]["tokens"], original[case]["finish"])
    same_fork = rows["own"]["native_fork"] == rows["donor"]["native_fork"]
    proof = {"protocol_sha256": sha(LOCK), "arm_sha256": {r: sha(REPORT / f"{r}.json") for r in ROLES},
             "exact_own_replay": exact, "identical_live_fork": same_fork, "donor_strict": donor["strict"],
             "verified_one_token_rescue": exact and same_fork and donor["strict"]}
    write_json(REPORT / "result.json", proof)
    print(proof, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    stages.add_parser("freeze")
    one = stages.add_parser("run")
    one.add_argument("role", choices=ROLES)
    one.add_argument("device")
    stages.add_parser("score")
    args = cli.parse_args()
    if args.stage == "freeze":
        freeze()
    elif args.stage == "run":
        run(args.role, args.device)
    else:
        score()
